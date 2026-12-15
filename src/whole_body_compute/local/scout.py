"""
VoiceFi Recon Scout Engine & Sovereign Airlock (Phase 1).
Pre-digests massive files, logs, and stack traces on-device using Local Metal
Daemons (:9380 gemma4-26b, :9379 voicefi-coder-mlx), Ollama, LiteRT, or
sub-5ms deterministic AST/trace slicing when thermally throttled.
"""

# [direct-edit]
import ast
import asyncio
import contextvars
import inspect
import json
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from whole_body_compute.core.env import (
    wbc_bool_env,
    wbc_env,
    wbc_float_env,
    wbc_is_testing,
)
from whole_body_compute.core.sqlite_db import connect_sqlite
from whole_body_compute.local.engine import LocalModelEngine, is_litert_available
from whole_body_compute.local.shadow_ledger import (
    is_external_models_drive_mounted,
    record_shadow_eval,
    strip_llm_fences_and_thoughts,
)
from whole_body_compute.local.supervisor import (
    HardwareTelemetry,
    ThermalSupervisor,
    default_supervisor,
)
from whole_body_compute.local.symbols import (
    LocalSymbolIndex,
    SymbolRecord,
    _tokenize_query,
)
from whole_body_compute.local.trace_parser import (
    extract_error_line,
    extract_js_frames,
    extract_python_frames,
    parse_traceback,
)

logger = logging.getLogger("whole_body_compute.local.scout")
_PREWARM_LOCK = threading.Lock()

# Ensure ThermalSupervisor.check_health().should_throttle contract is always available
if not hasattr(HardwareTelemetry, "should_throttle"):
    HardwareTelemetry.should_throttle = property(lambda self: not self.is_safe)  # type: ignore[attr-defined]

if not hasattr(ThermalSupervisor, "check_health"):
    ThermalSupervisor.check_health = ThermalSupervisor.get_telemetry  # type: ignore[attr-defined]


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
    error: Optional[str] = None
    budget: str = "auto"
    max_chars: int = 16_000

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def estimate_tokens(text: str) -> int:
    """Rough estimation of token count (~4 characters per token)."""
    if not text:
        return 0
    return max(1, len(text) // 4)


SCOUT_BUDGET_CHARS: Dict[str, int] = {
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


def resolve_scout_budget(
    target: Optional[Union[str, Path]],
    query: str = "",
    budget: str = "auto",
    max_tokens: Optional[int] = None,
    slices: Optional[List[str]] = None,
) -> Tuple[str, int]:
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


_DAEMON_CIRCUIT_BREAKER: Dict[str, float] = {}
_CIRCUIT_BREAKER_FILE = _resolve_circuit_breaker_file()
_CIRCUIT_BREAKER_LOCK = threading.Lock()
CIRCUIT_BREAKER_TTL: float = 60.0


def reset_daemon_circuit_breaker() -> None:
    """Reset the daemon circuit breaker state in memory and on disk (for tests). # [direct-edit]"""
    global _DAEMON_CIRCUIT_BREAKER
    with _CIRCUIT_BREAKER_LOCK:
        _DAEMON_CIRCUIT_BREAKER.clear()
        try:
            if _CIRCUIT_BREAKER_FILE.exists():
                _CIRCUIT_BREAKER_FILE.unlink(missing_ok=True)
        except Exception:
            pass


_METAL_9379_ALIASES = frozenset({"body-coder-mlx", "voicefi-coder-mlx"})
_METAL_9380_ALIASES = frozenset({"gemma4-26b", "localbench-specialist-router"})
_SCOUT_PROSE_LOG_CTX: contextvars.ContextVar[Optional[bool]] = contextvars.ContextVar(
    "_SCOUT_PROSE_LOG_CTX", default=None
)

_BACKEND_ERROR_PREFIXES = (
    "error generating from ",
    "invalid_argument:",
    "resource_exhausted:",
    "deadline_exceeded:",
    "failed_precondition:",
)


def _is_backend_error_response(text: Optional[str]) -> bool:
    """Detect LiteRT / local-server error strings returned inside HTTP 200 message content."""
    if not isinstance(text, str):
        return False
    cleaned = text.strip()
    if not cleaned:
        return False
    head = cleaned[:260].lower()
    if any(head.startswith(prefix) for prefix in _BACKEND_ERROR_PREFIXES):
        return True
    if "exceeding the maximum number of tokens allowed" in head and "invalid_argument" in head:
        return True
    return False


def _expand_circuit_keys(model_id: str) -> Tuple[str, ...]:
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


def _normalize_scout_query_scope(query: Optional[str] = None) -> str:
    """Normalize a scout query into a stable `query_scope` token (`'default'` for generic queries)."""
    norm = (query or "").strip().lower()
    if norm in _DEFAULT_SCOUT_QUERY_SCOPES:
        return "default"
    return norm


_LOG_AIRLOCK_ERROR_QUERY_RE = re.compile(
    r"\b(error|errors|exception|traceback|crash|fail|failed|failure|incident|bug|stack)\b",
    re.IGNORECASE,
)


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
        f"{raw_content}\0{norm_query}\0{resolved_budget}\0{resolved_max_chars}".encode(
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
    ):
        if col_name not in cols:
            conn.execute(f"ALTER TABLE scout_digest_cache ADD COLUMN {col_def};")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_scout_path_mtime_size "
        "ON scout_digest_cache(target_path, file_mtime_ns, file_size, query_scope);"
    )


def get_fresh_file_digest(
    file_path: Union[str, Path],
    query_scope: str = "default",
    db_path: Optional[Union[str, Path]] = None,
) -> Optional[Dict[str, Any]]:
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
            row = conn.execute(
                """
                SELECT cache_key, findings, model_name, input_tokens_est, output_tokens,
                       tokens_saved, target_path, file_mtime_ns, file_size, query_scope, updated_at
                FROM scout_digest_cache
                WHERE target_path = ? AND file_mtime_ns = ? AND file_size = ? AND query_scope = ?
                ORDER BY updated_at DESC LIMIT 1;
                """,
                (real_path, int(st.st_mtime_ns), int(st.st_size), norm_scope),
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
    except Exception:
        return None


class ReconScout:
    """
    On-device scout that reads large local files/logs and extracts concise,
    actionable insights for Antigravity and Claude Code with zero Donut-Hole truncation.
    """

    DEFAULT_SCOUT_INSTRUCTIONS = (
        "You are the VoiceFi Recon Scout. You run on-device to pre-digest raw files, logs, and code.\n"
        "Your mission is to find the exact root cause, key symbols, or answers requested.\n"
        "Be extremely concise, technical, and precise. Avoid fluff. Include relevant line numbers and code snippets."
    )

    CODE_EXTENSIONS = {
        ".py",
        ".pyi",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".sh",
        ".bash",
        ".zsh",
        ".yaml",
        ".yml",
        ".rs",
        ".go",
        ".swift",
    }
    LOG_EXTENSIONS = {".log", ".err", ".out", ".jsonl", ".trace"}

    def __init__(
        self,
        engine: Optional[LocalModelEngine] = None,
        symbol_index: Optional[LocalSymbolIndex] = None,
    ):
        self.engine = engine or LocalModelEngine()
        self.symbol_index = symbol_index or LocalSymbolIndex()

    def read_target_content(
        self,
        target_path: Union[str, Path],
        max_bytes: int = 500_000,
        query: str = "",
    ) -> tuple[str, int, bool]:
        """Read target file content safely up to max_bytes (reading head+tail if file exceeds max_bytes)."""
        expanded_str = os.path.expanduser(str(target_path))
        path = Path(expanded_str)
        if not path.exists():
            import glob as _glob

            if _glob.has_magic(expanded_str):
                matched = sorted(Path(m) for m in _glob.glob(expanded_str) if Path(m).is_file())
                if matched:
                    parts: List[str] = []
                    total_sz = 0
                    any_trunc = False
                    per_file_budget = max(4096, max_bytes // len(matched))
                    for mp in matched:
                        sub_txt, sub_sz, sub_tr = self.read_target_content(mp, max_bytes=per_file_budget)
                        parts.append(f"=== {mp} ===\n{sub_txt}")
                        total_sz += sub_sz
                        any_trunc = any_trunc or sub_tr
                    return "\n\n".join(parts), total_sz, any_trunc
            raise FileNotFoundError(f"Target path does not exist: {path}")

        if path.is_file():
            size = path.stat().st_size
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                if size <= max_bytes:
                    content = f.read()
                    truncated = False
                else:
                    head_bytes = max_bytes // 2
                    tail_bytes = max_bytes - head_bytes
                    head = f.read(head_bytes)
                    try:
                        f.seek(max(0, size - tail_bytes))
                        tail = f.read(tail_bytes)
                        content = head + "\n... [oversized file middle skipped at byte level] ...\n" + tail
                    except Exception:
                        content = head
                    truncated = True
            return content, size, truncated
        elif path.is_dir():
            content_parts = [f"Directory listing for: {path}"]
            total_size = 0
            file_count = 0
            ignore_dirs = {
                ".git",
                ".venv",
                "__pycache__",
                "node_modules",
                ".gemini",
                ".pytest_cache",
                ".ruff_cache",
                ".mypy_cache",
                "garageband_session",
                "parody_takes",
                "dist",
                "build",
                ".eggs",
                ".tox",
                "site-packages",
            }
            truncated = False
            scanned_files: list[Path] = []
            for root, dirs, files in os.walk(path):
                dirs[:] = sorted(d for d in dirs if d not in ignore_dirs and not d.startswith("."))
                for file in sorted(files):
                    if file.startswith(".") or file.endswith(
                        (
                            ".pyc",
                            ".png",
                            ".jpg",
                            ".jpeg",
                            ".wav",
                            ".mp3",
                            ".dmg",
                            ".dylib",
                            ".so",
                            ".DS_Store",
                        )
                    ):
                        continue
                    fp = Path(root) / file
                    try:
                        sz = fp.stat().st_size
                        total_size += sz
                        file_count += 1
                        if file_count <= 60:
                            content_parts.append(f" - {fp.relative_to(path)} ({sz} bytes)")
                        elif not truncated:
                            truncated = True
                            content_parts.append(" ... [listing capped at 60 files for fast local context]")
                        if sz <= 512_000 and len(scanned_files) < 250:
                            scanned_files.append(fp)
                    except Exception:
                        pass
                if len(scanned_files) >= 250 and file_count > 60:
                    break

            _dir_stopwords = {
                "the", "and", "for", "with", "this", "that", "from", "into", "where", "what",
                "which", "when", "how", "does", "are", "was", "were", "have", "has", "not",
                "summarize", "key", "structure", "findings", "files", "code", "file", "about",
            }
            q_terms = [
                t for t in re.findall(r"[a-z0-9_]{3,}", (query or "").lower())
                if t not in _dir_stopwords
            ][:8]
            if scanned_files:
                scored_hits: list[tuple[int, str, list[str]]] = []
                text_exts = {
                    ".py", ".ts", ".tsx", ".js", ".jsx", ".md", ".json",
                    ".yaml", ".yml", ".toml", ".sh", ".swift", ".rs", ".go",
                }
                for fp in scanned_files:
                    if fp.suffix.lower() not in text_exts:
                        continue
                    try:
                        rel_str = str(fp.relative_to(path))
                        txt = fp.read_text(encoding="utf-8", errors="replace")
                    except Exception:
                        continue
                    rel_low = rel_str.lower()
                    score = sum(3 for qt in q_terms if qt in rel_low) if q_terms else 0
                    matched_lines: list[str] = []
                    sym_lines: list[str] = []
                    for lno, ln in enumerate(txt.splitlines()[:1200], 1):
                        s = ln.strip()
                        if not s:
                            continue
                        if q_terms:
                            s_low = s.lower()
                            hit_cnt = sum(1 for qt in q_terms if qt in s_low)
                            if hit_cnt > 0:
                                score += hit_cnt
                                if len(matched_lines) < 4:
                                    matched_lines.append(f"    L{lno}: {s[:140]}")
                        if len(sym_lines) < 4 and re.match(r"^(?:async\s+)?(?:def|class|function|export\s+(?:function|class))\s+\w+", s):
                            sym_lines.append(f"    L{lno}: {s[:100]}")
                    if score > 0 or (not q_terms and sym_lines):
                        snippets = matched_lines if matched_lines else sym_lines[:3]
                        scored_hits.append((score, rel_str, snippets))
                if scored_hits:
                    scored_hits.sort(key=lambda item: (-item[0], item[1]))
                    content_parts.append("\n[Directory Symbol & Keyword Hits]:")
                    hit_chars = 0
                    for _sc, rel_str, snippets in scored_hits[:12]:
                        block = f"  * {rel_str}\n" + "\n".join(snippets)
                        if hit_chars + len(block) > 12_000:
                            break
                        content_parts.append(block)
                        hit_chars += len(block)
            return "\n".join(content_parts), total_size, truncated
        else:
            raise ValueError(f"Unsupported path type: {path}")

    def _is_log_or_trace(self, content: str, target_path: str) -> bool:
        ext = Path(target_path).suffix.lower()
        if ext in self.LOG_EXTENSIONS:
            return True
        if ext in self.CODE_EXTENSIONS:
            return False
        if "Traceback (most recent call last):" in content:
            return True
        if re.search(r"^(?:\d{4}-\d{2}-\d{2}|\[\d+|\w+\s+\d+\s+\d{2}:\d{2}:\d{2}).*\b(?:ERROR|CRITICAL|EXCEPTION|FATAL)\b", content, re.MULTILINE):
            return True
        return False

    def _is_prose_or_log_target(self, content: str, target_path: str) -> bool:
        """Return True for prose/documentation/crash-log targets suitable for specialist routing."""
        ext = Path(target_path).suffix.lower() if target_path else ""
        if ext in {".md", ".txt", ".rst", ".ips", ".log", ".jsonl"}:
            return True
        return self._is_log_or_trace(content, target_path)

    def _infer_prose_or_log_from_prompt(self, prompt: str) -> bool:
        ctx_val = _SCOUT_PROSE_LOG_CTX.get()
        if ctx_val is not None:
            return ctx_val
        m = re.search(r"^Target:\s*([^\n]+)", prompt, re.MULTILINE)
        target_line = m.group(1).strip() if m else ""
        if target_line:
            target_line = re.sub(r"\s+\(\d+\s+bytes,.*$", "", target_line)
            target_line = target_line.removesuffix(" [Airlock selective slice]").strip()
        return self._is_prose_or_log_target(prompt, target_line)

    def _render_in_memory_skeleton(
        self,
        content: str,
        target_path: str,
        symbols: List[SymbolRecord],
    ) -> str:
        """Render a deterministic .pyi skeleton directly from in-memory content & symbols."""
        p = Path(target_path)
        if not symbols and p.is_file():
            try:
                return self.symbol_index.render_skeleton(p)
            except Exception:
                pass

        sym_memories: Dict[str, List[str]] = {}
        if not os.environ.get("PYTEST_CURRENT_TEST") or wbc_env("WBC_DATA_DIR", strip=True) is not None:
            try:
                from whole_body_compute.local.dot_memory import get_dot_store

                sym_memories = get_dot_store().get_symbol_memories(
                    str(target_path), [s.name for s in symbols]
                )
            except Exception:
                sym_memories = {}

        out_lines = [f"# .pyi Airlock Skeleton: {p.name}"]
        for file_lesson in sym_memories.get("__file__", []):
            out_lines.append(f"# memory [file]: {file_lesson}")
        for s in symbols:
            if s.kind == "constant":
                out_lines.append(f"{s.signature or s.name}  # [L{s.start_line}-L{s.end_line}]")
            elif s.kind == "class":
                out_lines.append(f"\n{s.signature or ('class ' + s.name)}:  # [L{s.start_line}-L{s.end_line}]")
                if s.docstring:
                    out_lines.append(f'    """{s.docstring}"""')
                for cls_l in sym_memories.get(s.name, []):
                    out_lines.append(f"    # memory: {cls_l}")
            elif s.parent_class:
                out_lines.append(f"    {s.signature or ('def ' + s.name)}: ...  # [L{s.start_line}-L{s.end_line}]")
                if s.callees:
                    out_lines.append(f"        # callees: {', '.join(s.callees)}")
                if s.invariants:
                    out_lines.append(f"        # invariants: {', '.join(s.invariants)}")
                qual_s = f"{s.parent_class}.{s.name}"
                m_lessons: List[str] = []
                for l_str in sym_memories.get(qual_s, []) + sym_memories.get(s.name, []):
                    if l_str not in m_lessons:
                        m_lessons.append(l_str)
                for m_l in m_lessons:
                    out_lines.append(f"        # memory: {m_l}")
            else:
                out_lines.append(f"\n{s.signature or ('def ' + s.name)}: ...  # [L{s.start_line}-L{s.end_line}]")
                if s.docstring:
                    out_lines.append(f'    """{s.docstring}"""')
                if s.callees:
                    out_lines.append(f"    # callees: {', '.join(s.callees)}")
                if s.invariants:
                    out_lines.append(f"    # invariants: {', '.join(s.invariants)}")
                for fn_l in sym_memories.get(s.name, []):
                    out_lines.append(f"    # memory: {fn_l}")
        return "\n".join(out_lines)

    def select_deterministic_chunks(
        self,
        content: str,
        target_path: str,
        query: str,
        max_chars: int = 16_000,
        symbols: Optional[List[SymbolRecord]] = None,
        budget: Optional[str] = None,
    ) -> tuple[str, bool, List[str]]:
        """
        Eliminate the 'Donut Hole' truncation by deterministically selecting high-signal chunks:
        - For Python/code files: parse AST (or function blocks), score every AST node (class/def)
          against query tokens + callees, and pack the highest-scoring complete AST functions
          (with exact line numbers Lstart-Lend) plus the file's .pyi contract header so functions
          in the middle of a 2,000-line file are 100% visible.
        - For log/trace files: use trace_parser + reverse-tail sliding-window deduplication
          across the entire file to extract unique stack frames and error windows [-20, +10].
        """
        if not content:
            return "", False, []

        if self._is_log_or_trace(content, target_path):
            if self._is_jsonl_semantic_query(target_path, query):
                return self._select_jsonl_semantic_chunks(
                    content, target_path, query, max_chars=max_chars
                )
            return self._select_log_chunks(content, target_path, query, max_chars=max_chars)

        return self._select_code_chunks(
            content, target_path, query, max_chars=max_chars, symbols=symbols, budget=budget
        )

    def _select_code_chunks(
        self,
        content: str,
        target_path: str,
        query: str,
        max_chars: int = 16_000,
        symbols: Optional[List[SymbolRecord]] = None,
        budget: Optional[str] = None,
    ) -> tuple[str, bool, List[str]]:
        p = Path(target_path)
        ext = p.suffix.lower()
        lines = content.splitlines()
        total_lines = len(lines)

        if symbols is None:
            symbols = []
            if ext == ".py" or not ext:
                try:
                    tree = ast.parse(content, filename=str(p))
                    symbols = self.symbol_index._extract_ast_symbols(p, tree)
                except SyntaxError as exc:
                    lineno = exc.lineno or 1
                    start_ln = max(1, lineno - 25)
                    end_ln = min(total_lines, lineno + 25)
                    window_lines = [
                        f"# [SYNTAX ERROR FAIL-OPEN WINDOW] {p.name}",
                        f"# SyntaxError at line {lineno}: {exc.msg}",
                        f"# Showing raw lines [L{start_ln}-L{end_ln}] around line {lineno}:",
                    ]
                    for idx in range(start_ln, end_ln + 1):
                        marker = ">>> " if idx == lineno else "    "
                        window_lines.append(f"{marker}L{idx}: {lines[idx - 1]}")
                    text = "\n".join(window_lines)
                    return text[:max_chars], True, [f"SyntaxError@L{lineno}"]
                except Exception:
                    symbols = []
            else:
                symbols = self.symbol_index._parse_regex_fallback(p, content)

        if not symbols:
            if len(content) <= max_chars:
                return content, False, []
            half = max_chars // 2 - 100
            return (
                content[:half] + "\n... [truncated] ...\n" + content[-half:],
                True,
                [],
            )

        query_tokens = _tokenize_query(query)
        direct_scores: Dict[int, float] = {}

        for idx, sym in enumerate(symbols):
            score = 0.0
            name_low = sym.name.lower()
            name_parts = set(name_low.split("_"))
            sig_low = sym.signature.lower()
            doc_low = sym.docstring.lower()
            inv_low = " ".join(sym.invariants).lower()
            callees_low = {c.lower() for c in sym.callees}

            s_start = max(1, sym.start_line)
            s_end = min(total_lines, max(s_start, sym.end_line))
            body_text = "\n".join(lines[s_start - 1 : s_end]).lower()

            for tok in query_tokens:
                if tok == name_low or tok in name_parts:
                    score += 15.0
                elif tok in name_low:
                    score += 8.0
                if sym.parent_class and tok in sym.parent_class.lower():
                    score += 3.5
                if tok in sig_low:
                    score += 4.0
                if tok in doc_low:
                    score += 3.5
                if tok in callees_low:
                    score += 3.0
                if tok in inv_low:
                    score += 2.5
                if tok in body_text:
                    score += 2.5

            if sym.kind == "class":
                score *= 0.3
            elif sym.kind == "constant":
                score *= 0.25
            direct_scores[idx] = score

        # 2-hop decayed callee / caller neighborhood propagation
        final_scores: Dict[int, float] = dict(direct_scores)
        name_map: Dict[str, List[int]] = {}
        for idx, sym in enumerate(symbols):
            name_map.setdefault(sym.name, []).append(idx)

        callers_map: Dict[str, List[int]] = {}
        for caller_idx, other in enumerate(symbols):
            for c_name in other.callees:
                callers_map.setdefault(c_name, []).append(caller_idx)

        for idx, sym in enumerate(symbols):
            base = direct_scores.get(idx, 0.0)
            if base <= 0:
                continue

            hop1_callees: Set[int] = set()
            hop1_callers: Set[int] = set()

            # Hop 1: Boost callees (+0.30)
            for callee in sym.callees:
                for c_idx in name_map.get(callee, []):
                    if c_idx != idx:
                        hop1_callees.add(c_idx)
                        final_scores[c_idx] = final_scores.get(c_idx, 0.0) + (base * 0.30)

            # Hop 1: Boost callers (+0.25)
            for caller_idx in callers_map.get(sym.name, []):
                if caller_idx != idx:
                    hop1_callers.add(caller_idx)
                    final_scores[caller_idx] = final_scores.get(caller_idx, 0.0) + (base * 0.25)

            hop1_all = hop1_callees | hop1_callers

            # Hop 2: 2-hop callees (+0.12), 2-hop callers (+0.10)
            hop2_seen_callees: Set[int] = set()
            hop2_seen_callers: Set[int] = set()

            for h_idx in hop1_all:
                h_sym = symbols[h_idx]
                for h_callee in h_sym.callees:
                    for c2_idx in name_map.get(h_callee, []):
                        if c2_idx != idx and c2_idx not in hop1_all and c2_idx not in hop2_seen_callees:
                            hop2_seen_callees.add(c2_idx)
                            final_scores[c2_idx] = final_scores.get(c2_idx, 0.0) + (base * 0.12)

                for r2_idx in callers_map.get(h_sym.name, []):
                    if r2_idx != idx and r2_idx not in hop1_all and r2_idx not in hop2_seen_callers:
                        hop2_seen_callers.add(r2_idx)
                        final_scores[r2_idx] = final_scores.get(r2_idx, 0.0) + (base * 0.10)

        ranked = sorted(
            range(len(symbols)),
            key=lambda i: (
                final_scores.get(i, 0.0),
                1 if symbols[i].kind not in ("class", "constant") else 0,
                -symbols[i].start_line,
            ),
            reverse=True,
        )

        is_compact = (budget == "compact") or (
            budget is None and max_chars <= SCOUT_BUDGET_CHARS["compact"]
        )

        # Build .pyi contract header:
        # - In compact mode, filter to top matching symbols + enclosing class framing so
        #   middle-of-file matches keep exact [Lstart-Lend] anchors & invariants within budget.
        # - In standard/deep mode, render full skeleton capped at ~35% of max_chars.
        if is_compact:
            positive_ranked = [i for i in ranked if final_scores.get(i, 0.0) > 0]
            outline_indices = (positive_ranked[:6] if positive_ranked else ranked[:4])
            selected_idx_set: Set[int] = set(outline_indices)
            needed_classes: Set[str] = {
                symbols[i].parent_class for i in outline_indices if symbols[i].parent_class
            }
            if needed_classes:
                for idx, sym in enumerate(symbols):
                    if sym.kind == "class" and sym.name in needed_classes:
                        selected_idx_set.add(idx)
            outline_symbols = [symbols[i] for i in sorted(selected_idx_set)]
            skeleton = self._render_in_memory_skeleton(content, target_path, outline_symbols)
            if len(outline_symbols) < len(symbols):
                skeleton = (
                    f"# [compact outline: {len(outline_symbols)}/{len(symbols)} symbols]\n"
                    + skeleton
                )
            skel_budget = min(max(300, int(max_chars * 0.30)), 1_000)
        else:
            skeleton = self._render_in_memory_skeleton(content, target_path, symbols)
            skel_budget = max(600, int(max_chars * 0.35))

        if len(skeleton) > skel_budget:
            skeleton = skeleton[:skel_budget] + "\n# ... [.pyi skeleton condensed]"

        sections: List[str] = [
            "### .pyi Contract Header",
            skeleton,
            "### Highest-Scoring AST Slices",
        ]
        used_chars = sum(len(s) + 2 for s in sections)
        included_symbols: List[str] = []

        func_candidates = [
            i for i in ranked if symbols[i].kind not in ("class", "constant")
        ] or ranked
        max_slices = 2 if is_compact else len(func_candidates)

        for idx in func_candidates:
            if len(included_symbols) >= max_slices:
                break
            sym = symbols[idx]
            s_start = max(1, sym.start_line)
            s_end = min(total_lines, max(s_start, sym.end_line))
            qual_name = f"{sym.parent_class}.{sym.name}" if sym.parent_class else sym.name

            block_lines = [
                f"# AST Symbol: {qual_name} [L{s_start}-L{s_end}] (score={final_scores.get(idx, 0.0):.1f})"
            ]
            for ln in range(s_start, s_end + 1):
                block_lines.append(f"L{ln}: {lines[ln - 1]}")
            block_str = "\n".join(block_lines)

            if used_chars + len(block_str) + 2 > max_chars:
                if not included_symbols:
                    # Ensure at least the top-1 matching function is included while preserving its anchor
                    avail = max(200, max_chars - used_chars - 24)
                    if len(block_str) > avail:
                        trimmed_lines: List[str] = []
                        acc = 0
                        for bl in block_lines:
                            if trimmed_lines and acc + len(bl) + 1 > avail:
                                break
                            trimmed_lines.append(bl)
                            acc += len(bl) + 1
                        block_str = "\n".join(trimmed_lines)[:avail]
                    sections.append(block_str)
                    used_chars += len(block_str) + 2
                    included_symbols.append(sym.name)
                break

            sections.append(block_str)
            used_chars += len(block_str) + 2
            included_symbols.append(sym.name)

            # Stop once we have packed the relevant matches if remaining symbols have 0 score
            if len(included_symbols) >= 6 and final_scores.get(idx, 0.0) <= 0:
                break

        chunked = "\n\n".join(sections)
        was_truncated = len(content) > max_chars or len(included_symbols) < len(func_candidates)
        return chunked[:max_chars], was_truncated, included_symbols

    _JSONL_STOPWORDS = frozenset({
        "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
        "what", "when", "where", "which", "who", "how", "why", "did", "does",
        "can", "could", "would", "should", "have", "has", "had", "into", "about",
        "find", "show", "get", "list", "summarize", "file", "jsonl",
    })

    @staticmethod
    def _is_jsonl_semantic_query(target_path: str, query: str) -> bool:
        if Path(str(target_path)).suffix.lower() != ".jsonl":
            return False
        if _normalize_scout_query_scope(query) == "default":
            return False
        return not _LOG_AIRLOCK_ERROR_QUERY_RE.search(query or "")

    @staticmethod
    def _build_jsonl_digest(
        content: str,
        target_path: str,
        *,
        max_chars: int = 10_000,
    ) -> str:
        """Extract a deterministic structured summary from a .jsonl or transcript.jsonl file."""
        lines = content.splitlines()
        total_lines = len(lines)
        parsed_count = 0
        user_requests: list[str] = []
        assistant_replies: list[str] = []
        errors: list[str] = []
        tool_counts: dict[str, int] = {}

        def _clip(text: str, limit: int = 240) -> str:
            one_line = " ".join(str(text or "").split())
            if len(one_line) <= limit:
                return one_line
            return one_line[: max(20, limit - 3)].rstrip() + "..."

        def _extract_text(obj: Any) -> str:
            if isinstance(obj, str):
                return obj
            if isinstance(obj, list):
                parts: list[str] = []
                for item in obj:
                    if isinstance(item, str):
                        parts.append(item)
                    elif isinstance(item, dict):
                        if isinstance(item.get("text"), str):
                            parts.append(item["text"])
                        elif isinstance(item.get("content"), str):
                            parts.append(item["content"])
                return "\n".join(p for p in parts if p)
            if isinstance(obj, dict):
                if isinstance(obj.get("text"), str):
                    return obj["text"]
                if "content" in obj:
                    return _extract_text(obj["content"])
                if "parts" in obj:
                    return _extract_text(obj["parts"])
            return ""

        def _record_tool(name: Any) -> None:
            tname = str(name or "").strip()
            if tname:
                tool_counts[tname] = tool_counts.get(tname, 0) + 1

        for idx, raw_ln in enumerate(lines):
            stripped = raw_ln.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except Exception:
                low = stripped.lower()
                if "error" in low or "traceback" in low or "exception" in low:
                    errors.append(f"L{idx + 1}: {_clip(stripped, 220)}")
                continue

            if not isinstance(rec, dict):
                continue
            parsed_count += 1

            # Extract tool calls across common schemas (Antigravity, Claude Code, OpenAI, MCP)
            for tc_key in ("tool_calls", "toolCalls", "calls"):
                tc_val = rec.get(tc_key)
                if isinstance(tc_val, list):
                    for tc in tc_val:
                        if isinstance(tc, dict):
                            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                            _record_tool(tc.get("name") or tc.get("toolName") or fn.get("name"))
            if rec.get("type") in ("tool_use", "tool_call", "function_call") or rec.get("tool_name") or rec.get("toolName"):
                _record_tool(rec.get("tool_name") or rec.get("toolName") or rec.get("name"))

            msg = rec.get("message") if isinstance(rec.get("message"), dict) else rec
            parts = msg.get("parts") if isinstance(msg.get("parts"), list) else rec.get("parts")
            if isinstance(parts, list):
                for part in parts:
                    if isinstance(part, dict):
                        fc = part.get("functionCall") or part.get("function_call")
                        if isinstance(fc, dict):
                            _record_tool(fc.get("name"))
            content_blocks = msg.get("content") if isinstance(msg.get("content"), list) else None
            if isinstance(content_blocks, list):
                for blk in content_blocks:
                    if isinstance(blk, dict) and blk.get("type") == "tool_use":
                        _record_tool(blk.get("name"))

            role = str(
                msg.get("role")
                or rec.get("role")
                or rec.get("type")
                or rec.get("author")
                or rec.get("speaker")
                or ""
            ).strip().lower()
            text_val = _extract_text(msg) or _extract_text(rec.get("text") or rec.get("user_request") or "")
            if role in ("user", "human") or rec.get("user_request"):
                req_txt = _clip(rec.get("user_request") or text_val, 240)
                if req_txt:
                    user_requests.append(f"L{idx + 1}: {req_txt}")
            elif role in ("assistant", "model"):
                rep_txt = _clip(text_val, 360)
                if rep_txt:
                    assistant_replies.append(f"L{idx + 1}: {rep_txt}")

            err_val = rec.get("error") or rec.get("exception")
            is_err = bool(err_val) or bool(rec.get("isError") or rec.get("is_error")) or str(rec.get("status") or "").lower() == "error" or str(rec.get("level") or "").upper() in ("ERROR", "CRITICAL", "FATAL")
            if is_err:
                err_txt = _clip(err_val if isinstance(err_val, str) else (text_val or json.dumps(rec, ensure_ascii=False)), 220)
                if err_txt:
                    errors.append(f"L{idx + 1}: {err_txt}")

        sections: list[str] = [
            f"### JSONL Transcript Digest: `{Path(target_path).name}` ({total_lines} lines, {parsed_count} JSON records)"
        ]
        if tool_counts:
            top_tools = sorted(tool_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:15]
            sections.append(
                "#### Tool Counts\n" + "\n".join(f"- `{name}`: {cnt}" for name, cnt in top_tools)
            )
        if user_requests:
            kept_reqs = user_requests if len(user_requests) <= 8 else (user_requests[:3] + ["..."] + user_requests[-4:])
            sections.append(
                f"#### User Requests ({len(user_requests)})\n" + "\n".join(f"- {r}" for r in kept_reqs)
            )
        if assistant_replies:
            kept_reps = assistant_replies[-3:]
            sections.append(
                f"#### Final Replies ({len(assistant_replies)} total, showing last {len(kept_reps)})\n"
                + "\n".join(f"- {r}" for r in kept_reps)
            )
        if errors:
            kept_errs = errors[-10:]
            sections.append(
                f"#### Errors ({len(errors)} total, showing last {len(kept_errs)})\n"
                + "\n".join(f"- {e}" for e in kept_errs)
            )
        if len(sections) == 1:
            tail_preview = [f"L{i + 1}: {_clip(ln, 200)}" for i, ln in enumerate(lines[-8:]) if ln.strip()]
            if tail_preview:
                sections.append("#### Recent Records\n" + "\n".join(f"- {t}" for t in tail_preview))

        digest = "\n\n".join(sections)
        if max_chars > 0 and len(digest) > max_chars:
            digest = digest[: max(0, max_chars - 24)].rstrip() + "\n... [digest truncated]"
        return digest

    def _select_jsonl_semantic_chunks(
        self,
        content: str,
        target_path: str,
        query: str,
        max_chars: int = 16_000,
    ) -> tuple[str, bool, list[str]]:
        """Select tail + query-keyword-matching JSONL lines for non-error semantic queries."""
        lines = content.splitlines()
        total_lines = len(lines)
        if not lines:
            return "", False, []

        raw_tokens = _tokenize_query(query)
        query_tokens = [
            t for t in raw_tokens if len(t) >= 3 and t not in self._JSONL_STOPWORDS
        ] or raw_tokens

        per_line_cap = max(280, max_chars // 3)

        def _fmt_line(ln_num: int, text: str) -> str:
            cleaned = text.strip()
            if len(cleaned) > per_line_cap:
                half = max(100, (per_line_cap - 15) // 2)
                cleaned = f"{cleaned[:half]} ... {cleaned[-half:]}"
            return f"L{ln_num}: {cleaned}"

        header = f"### JSONL Semantic Slices for `{Path(target_path).name}` ({total_lines} lines)"
        tail_budget = max(400, int((max_chars - len(header) - 120) * 0.5))

        tail_entries: list[tuple[int, str]] = []
        tail_chars = 0
        for idx in range(total_lines - 1, -1, -1):
            ln_num = idx + 1
            fmt = _fmt_line(ln_num, lines[idx])
            if tail_entries and tail_chars + len(fmt) + 1 > tail_budget:
                break
            if not tail_entries and len(fmt) > tail_budget:
                fmt = fmt[: max(120, tail_budget - 4)] + " ..."
            tail_entries.append((ln_num, fmt))
            tail_chars += len(fmt) + 1
            if len(tail_entries) >= 30:
                break
        tail_entries.reverse()
        tail_start_ln = tail_entries[0][0] if tail_entries else total_lines + 1

        markers: list[str] = []
        scored_earlier: list[tuple[int, int, str]] = []
        for idx, raw_ln in enumerate(lines):
            ln_num = idx + 1
            low_ln = raw_ln.lower()
            hits = sum(1 for tok in query_tokens if tok in low_ln) if query_tokens else 0
            if hits > 0:
                if ln_num >= tail_start_ln:
                    if len(markers) < 15:
                        markers.append(f"L{ln_num}")
                else:
                    scored_earlier.append((hits, ln_num, _fmt_line(ln_num, raw_ln)))

        scored_earlier.sort(key=lambda item: (item[0], item[1]), reverse=True)

        tail_section_header = f"### Tail JSONL Lines [L{tail_start_ln}-L{total_lines}]"
        tail_block = "\n".join([tail_section_header, *(fmt for _, fmt in tail_entries)])

        reserved_chars = len(header) + len(tail_block) + 48
        match_budget = max(0, max_chars - reserved_chars)
        chosen_matches: list[tuple[int, str]] = []
        match_chars = 0
        for _, ln_num, fmt in scored_earlier:
            if match_chars + len(fmt) + 1 > match_budget:
                continue
            chosen_matches.append((ln_num, fmt))
            match_chars += len(fmt) + 1
            if len(chosen_matches) >= 24:
                break
        chosen_matches.sort(key=lambda item: item[0])

        for ln_num, _ in chosen_matches:
            if len(markers) < 15:
                markers.append(f"L{ln_num}")

        if not chosen_matches and tail_start_ln > 1:
            spare_budget = max(0, max_chars - (len(header) + len(tail_block) + 32))
            extra_tail: list[tuple[int, str]] = []
            extra_chars = 0
            for idx in range(tail_start_ln - 2, -1, -1):
                ln_num = idx + 1
                fmt = _fmt_line(ln_num, lines[idx])
                if extra_chars + len(fmt) + 1 > spare_budget:
                    break
                extra_tail.append((ln_num, fmt))
                extra_chars += len(fmt) + 1
                if len(extra_tail) >= 30:
                    break
            if extra_tail:
                extra_tail.reverse()
                tail_entries = extra_tail + tail_entries
                tail_start_ln = tail_entries[0][0]
                tail_block = "\n".join(
                    [f"### Tail JSONL Lines [L{tail_start_ln}-L{total_lines}]", *(fmt for _, fmt in tail_entries)]
                )

        sections = [header]
        if chosen_matches:
            sections.append(
                "\n".join(["### Query-Matched JSONL Lines", *(fmt for _, fmt in chosen_matches)])
            )
        sections.append(tail_block)

        out_text = "\n\n".join(sections)
        included_count = len(chosen_matches) + len(tail_entries)
        was_truncated = len(content) > max_chars or included_count < total_lines
        return out_text[:max_chars], was_truncated, markers

    def _select_log_chunks(
        self,
        content: str,
        target_path: str,
        query: str,
        max_chars: int = 16_000,
    ) -> tuple[str, bool, List[str]]:
        """
        Use trace_parser + reverse-tail sliding-window deduplication across the entire
        file to extract unique stack frames and error windows [-20, +10].
        """
        lines = content.splitlines()
        total_lines = len(lines)
        parsed = parse_traceback(content, fallback_target=target_path)
        py_frames = extract_python_frames(content)
        js_frames = extract_js_frames(content)
        err_type, err_msg = extract_error_line(content)

        markers: List[str] = []
        header_lines = [
            f"### Trace & Log Digest for `{Path(target_path).name}` ({total_lines} lines)"
        ]
        if err_type or parsed.error_type:
            et = err_type or parsed.error_type
            em = err_msg or parsed.error_message or ""
            header_lines.append(f"- Primary Error: `{et}: {em}`")
            markers.append(f"{et}: {em}"[:80])
        if parsed.target_file:
            loc = f"{parsed.target_file}:{parsed.line_number}" if parsed.line_number else parsed.target_file
            header_lines.append(f"- Deepest User Target: `{loc}`")
            markers.append(loc)
        if parsed.instruction:
            header_lines.append(f"- Actionable Instruction: {parsed.instruction}")

        # Unique stack frames (reverse order from tail)
        unique_frames: List[str] = []
        seen_frames: Set[Tuple[str, int]] = set()
        for fp, ln in reversed(py_frames + js_frames):
            if (fp, ln) not in seen_frames:
                seen_frames.add((fp, ln))
                unique_frames.append(f"{fp}:L{ln}")
                if f"{Path(fp).name}:L{ln}" not in markers:
                    markers.append(f"{Path(fp).name}:L{ln}")
                if len(unique_frames) >= 12:
                    break
        if unique_frames:
            header_lines.append("- Unique Stack Frames (tail-first): " + ", ".join(unique_frames))

        # Extract structured incident identifiers & verbatim high-severity error lines (<2ms pre-filter)
        incident_meta: Dict[str, str] = {}
        verbatim_errors: List[str] = []
        seen_verbatim_sigs: Set[str] = set()
        high_sev_markers = (
            "[error]", " error ", "error:", "[critical]", "[fatal]", "panic",
            "zerodivisionerror", "valueerror", "typeerror", "keyerror", "runtimeerror",
            "attributeerror", "connectionrefusederror", "permissionerror", "assertionerror",
            "unhandled exception",
        )
        for idx_ln, raw_l in enumerate(lines):
            low_l = raw_l.lower()
            if any(m in low_l for m in high_sev_markers):
                if not incident_meta.get("request_id"):
                    req_m = re.search(r"\b(req_[a-zA-Z0-9_-]+)\b", raw_l) or re.search(r"request_id[=:]\s*([a-zA-Z0-9_-]+)", raw_l)
                    if req_m:
                        incident_meta["request_id"] = req_m.group(1)
                if not incident_meta.get("account_id"):
                    acct_m = re.search(r"\b(acct_[a-zA-Z0-9_-]+)\b", raw_l) or re.search(r"account(?:_id)?[=:]\s*([a-zA-Z0-9_-]+)", raw_l)
                    if acct_m:
                        incident_meta["account_id"] = acct_m.group(1)
                if not incident_meta.get("exception"):
                    exc_m = re.search(r"\b([A-Za-z0-9_]*(?:Error|Exception))\b", raw_l)
                    if exc_m:
                        incident_meta["exception"] = exc_m.group(1)
                if not incident_meta.get("function"):
                    fn_m = re.search(r"\bin\s+([A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)+)\b", raw_l)
                    if fn_m:
                        incident_meta["function"] = fn_m.group(1)
                if not incident_meta.get("location"):
                    loc_m = re.search(r"\b([A-Za-z0-9_./-]+\.py:\d+)\b", raw_l)
                    if loc_m:
                        incident_meta["location"] = loc_m.group(1)

                v_sig = re.sub(r"0x[0-9a-fA-F]+|\d+", "#", low_l.strip())[:100]
                if v_sig not in seen_verbatim_sigs and len(verbatim_errors) < 8:
                    seen_verbatim_sigs.add(v_sig)
                    verbatim_errors.append(f"L{idx_ln + 1}: {raw_l.strip()}")

        if incident_meta:
            header_lines.append("- Extracted Incident Metadata: `" + json.dumps(incident_meta) + "`")
        if verbatim_errors:
            header_lines.append("### Verbatim High-Severity Error Lines")
            header_lines.extend(verbatim_errors)

        # Reverse-tail sliding-window deduplication across the ENTIRE file (2-tier severity priority)
        query_tokens = [
            t for t in _tokenize_query(query)
            if t not in {"find", "line", "lines", "extract", "type", "name", "function", "file", "log", "show", "get"}
        ]
        error_keywords = ("traceback", "error", "exception", "critical", "fatal", "panic", "failed", "assert")
        seen_signatures: Set[str] = set()
        windows: List[Tuple[int, int, str]] = []  # (start_ln, end_ln, label)
        covered_lines: Set[int] = set()

        # Pass 1: High-severity error/traceback lines first; Pass 2: Query-token matches
        for pass_num in (1, 2):
            if len(windows) >= 10:
                break
            for idx in range(total_lines - 1, -1, -1):
                line = lines[idx]
                low = line.lower()
                is_err = any(k in low for k in error_keywords)
                is_q = any(t in low for t in query_tokens) if query_tokens else False
                if pass_num == 1 and not is_err:
                    continue
                if pass_num == 2 and (is_err or not is_q):
                    continue

                ln_num = idx + 1
                if ln_num in covered_lines:
                    continue

                # Normalize line to deduplicate repeated identical log entries (including prefixed IDs like req_88201)
                norm_sig = re.sub(r"0x[0-9a-fA-F]+|\d+", "#", low.strip())[:100]
                if norm_sig in seen_signatures:
                    continue
                seen_signatures.add(norm_sig)

                w_start = max(1, ln_num - 20)
                w_end = min(total_lines, ln_num + 10)
                for covered in range(w_start, w_end + 1):
                    covered_lines.add(covered)
                    cov_sig = re.sub(
                        r"0x[0-9a-fA-F]+|\d+", "#", lines[covered - 1].lower().strip()
                    )[:100]
                    seen_signatures.add(cov_sig)

                label = line.strip()[:100]
                windows.append((w_start, w_end, label))
                if label not in markers and len(markers) < 15:
                    markers.append(label)

                if len(windows) >= 10:
                    break

        sections = ["\n".join(header_lines)]
        used_chars = len(sections[0])

        if windows:
            sections.append("### Deduplicated Error Windows [-20, +10] (Reverse-Tail Order)")
            used_chars += len(sections[-1]) + 2
            for w_start, w_end, label in windows:
                win_lines = [f"# Window [L{w_start}-L{w_end}]: {label}"]
                prev_sig = None
                repeat_count = 0
                for ln in range(w_start, w_end + 1):
                    raw_ln = lines[ln - 1]
                    cur_sig = re.sub(r"0x[0-9a-fA-F]+|\d+", "#", raw_ln.lower().strip())[:100]
                    if cur_sig and cur_sig == prev_sig:
                        repeat_count += 1
                        if repeat_count <= 2:
                            win_lines.append(f"L{ln}: {raw_ln}")
                        elif repeat_count == 3:
                            win_lines.append("    ... [repeated similar log lines collapsed] ...")
                    else:
                        prev_sig = cur_sig
                        repeat_count = 1
                        win_lines.append(f"L{ln}: {raw_ln}")
                win_block = "\n".join(win_lines)
                if used_chars + len(win_block) + 2 > max_chars:
                    break
                sections.append(win_block)
                used_chars += len(win_block) + 2
        else:
            # No error keywords found; include tail window of log
            tail_start = max(1, total_lines - 60)
            tail_lines = [f"# Log Tail [L{tail_start}-L{total_lines}]"]
            for ln in range(tail_start, total_lines + 1):
                tail_lines.append(f"L{ln}: {lines[ln - 1]}")
            sections.append("\n".join(tail_lines))

        out_text = "\n\n".join(sections)
        was_truncated = len(content) > max_chars or len(out_text) < len(content)
        return out_text[:max_chars], was_truncated, markers

    @staticmethod
    def _swap_bypass_threshold_gb() -> float:
        return max(1.0, wbc_float_env("WBC_SCOUT_SWAP_BYPASS_GB", default=8.0))

    def _is_swap_pressured(self, health: Any) -> bool:
        """Return True when swap pressure would cause local LLM weights to thrash (>10s latency)."""
        try:
            if isinstance(health, dict):
                swap_gb = float(health.get("swap_used_gb", 0.0) or 0.0)
                free_gb = float(health.get("free_ram_gb", 0.0) or 0.0)
                total_gb = float(health.get("total_ram_gb", 0.0) or 0.0)
                swap_state = str(health.get("swap_state", "") or "").strip().lower()
            else:
                swap_gb = float(getattr(health, "swap_used_gb", 0.0) or 0.0)
                free_gb = float(getattr(health, "free_ram_gb", 0.0) or 0.0)
                total_gb = float(getattr(health, "total_ram_gb", 0.0) or 0.0)
                swap_state = str(getattr(health, "swap_state", "") or "").strip().lower()
        except (TypeError, ValueError):
            return False

        if swap_state in ("elevated", "thrashing"):
            return True
        threshold_gb = self._swap_bypass_threshold_gb()
        if swap_gb < threshold_gb:
            return False
        # Only bypass when free RAM is below the comfortable headroom ceiling (e.g. <10 GB on 24 GB Mac)
        headroom_gb = max(10.0, total_gb * 0.25) if total_gb > 0 else 10.0
        return free_gb <= 0.0 or free_gb < headroom_gb

    def _read_supervisor_health(self) -> Any:
        """Read health from check_health() (if present/mocked) or ThermalSupervisor.get_telemetry()."""
        chk = getattr(default_supervisor, "check_health", None)
        if callable(chk):
            if wbc_is_testing() and getattr(chk, "__qualname__", "") == "ThermalSupervisor.check_health":
                return None
            return chk()
        get_telem = getattr(default_supervisor, "get_telemetry", None)
        if callable(get_telem):
            if wbc_is_testing() and getattr(get_telem, "__qualname__", "") == "ThermalSupervisor.get_telemetry":
                return None
            return get_telem()
        return None

    def _is_thermally_throttled(self) -> bool:
        """Check if ThermalSupervisor reports active thermal throttling or high swap pressure."""
        try:
            health = self._read_supervisor_health()
            if health is None:
                return False
            if isinstance(health, dict):
                if "should_throttle" in health:
                    if bool(health["should_throttle"]):
                        return True
                elif not bool(health.get("healthy", health.get("is_safe", True))):
                    return True
                return self._is_swap_pressured(health)
            if bool(getattr(health, "should_throttle", not getattr(health, "is_safe", True))):
                return True
            return self._is_swap_pressured(health)
        except Exception:
            return False

    def _classify_airlock_bypass_tag(self) -> str:
        """Distinguish thermal throttling, swap pressure, and local LLM offline when bypassing LLM prose."""
        health: Any = None
        thermal_state = ""
        try:
            health = self._read_supervisor_health()
            if isinstance(health, dict):
                thermal_state = str(health.get("thermal_state", "") or "").strip().lower()
            elif health is not None:
                thermal_state = str(getattr(health, "thermal_state", "") or "").strip().lower()
        except Exception:
            thermal_state = ""

        is_nominal_thermal = thermal_state in ("nominal", "normal", "ok", "clean")
        if is_nominal_thermal and health is not None and self._is_swap_pressured(health):
            return "deterministic-airlock [swap-pressure-bypass]"

        local_llm_online = (
            self._is_port_open("127.0.0.1", 9379, timeout=0.025)
            or self._is_port_open("127.0.0.1", 11434, timeout=0.025)
        )
        if is_nominal_thermal and not local_llm_online:
            return "deterministic-airlock [local-llm-offline]"
        return "deterministic-airlock [thermal-throttle-bypass]"

    def _find_similar_files(self, missing_path: Union[str, Path], max_matches: int = 5) -> List[str]:
        """Search workspace for files with similar names or stem tokens when a target file is not found."""
        p = Path(str(missing_path))
        stem_tokens = [
            t.lower()
            for t in re.split(r"[_\-\./\s]+", p.stem)
            if len(t) >= 3 and t.lower() not in {"src", "whole", "body", "compute", "test", "tests", "local"}
        ]
        target_name_lower = p.name.lower()
        scored: List[Tuple[int, str]] = []
        ignore_dirs = {
            ".git", ".venv", "__pycache__", "node_modules", ".gemini",
            ".pytest_cache", ".ruff_cache", ".mypy_cache", "dist", "build",
        }
        search_root = Path.cwd()
        try:
            for root, dirs, files in os.walk(search_root):
                dirs[:] = [d for d in dirs if d not in ignore_dirs and not d.startswith(".")]
                for f in files:
                    if f.endswith((".pyc", ".DS_Store")):
                        continue
                    fl = f.lower()
                    rel = str(Path(root, f).relative_to(search_root))
                    score = 0
                    if fl == target_name_lower:
                        score += 100
                    elif p.stem.lower() and p.stem.lower() in fl:
                        score += 50
                    for tok in stem_tokens:
                        if tok in rel.lower():
                            score += 15
                    if score > 0:
                        scored.append((score, rel))
        except Exception:
            pass
        scored.sort(key=lambda item: (-item[0], len(item[1]), item[1]))
        return [rel for _, rel in scored[:max_matches]]

    @staticmethod
    def _is_port_open(host: str, port: int, timeout: float = 0.025) -> bool:
        """Fast <25ms TCP socket check before issuing HTTP requests to local daemons."""
        import socket

        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except Exception:
            return False

    def _query_local_metal_daemons(
        self,
        prompt: str,
        system_prompt: str,
        is_prose_or_log: bool | None = None,
        *,
        budget: str = "auto",
        max_tokens: int | None = None,
    ) -> tuple[str | None, str | None]:
        """
        Query Local Metal Daemons on :9379 (body-coder-mlx, aliased as voicefi-coder-mlx) first for
        budget-scaled generation (compact=450, standard/auto=900, deep=1500 tokens), then :9380
        (gemma4-26b when external drive mounted, else localbench-specialist-router) before falling back to Ollama.
        Stages >32KB prompt bodies once in the 16KB ZeroCopySharedSlab (`x_wbc_zero_copy_slab`) so HTTP JSON
        payloads omit duplicate multi-kilobyte file text.
        """
        prose_or_log = (
            self._infer_prose_or_log_from_prompt(prompt)
            if is_prose_or_log is None
            else bool(is_prose_or_log)
        )
        norm_budget = (budget or "auto").strip().lower()
        if norm_budget == "compact":
            max_toks, timeout_9379, timeout_9380 = 450, 3.2, 2.2
        elif norm_budget == "deep":
            max_toks, timeout_9379, timeout_9380 = 1500, 8.5, 5.5
        else:
            max_toks, timeout_9379, timeout_9380 = 900, 5.5, 3.5

        if max_tokens is not None and int(max_tokens) > 0:
            max_toks = max(160, min(2048, int(max_tokens)))

        model_9380 = (
            "gemma4-26b"
            if is_external_models_drive_mounted()
            else "localbench-specialist-router"
        )
        live_prose_opt_in = wbc_bool_env("WBC_SCOUT_PROSE_ROUTER") and prose_or_log
        if live_prose_opt_in:
            daemons = [
                ("localbench-specialist-router", 9380, "http://127.0.0.1:9380/v1/chat/completions", timeout_9380, max_toks),
                ("body-coder-mlx", 9379, "http://127.0.0.1:9379/v1/chat/completions", timeout_9379, max_toks),
            ]
        else:
            daemons = [
                ("body-coder-mlx", 9379, "http://127.0.0.1:9379/v1/chat/completions", timeout_9379, max_toks),
                (model_9380, 9380, "http://127.0.0.1:9380/v1/chat/completions", timeout_9380, max_toks),
            ]

        shared_slab_ref: Optional[Dict[str, Any]] = None
        slab_staged_attempted = False

        for model_id, port, endpoint, timeout_sec, max_toks in daemons:
            if _is_daemon_circuit_open(model_id):
                continue
            if not self._is_port_open("127.0.0.1", port, timeout=0.025):
                continue
            if not slab_staged_attempted:
                slab_staged_attempted = True
                if len(prompt.encode("utf-8", errors="replace")) > 32768 and not wbc_bool_env("WBC_DISABLE_ZERO_COPY_SLAB"):
                    try:
                        from whole_body_compute.local.metal_accel import stage_context_in_shared_slab

                        shared_slab_ref = stage_context_in_shared_slab(prompt)
                    except Exception:
                        shared_slab_ref = None

            wire_prompt = "[WBC_ZERO_COPY_SLAB_ATTACHED]" if shared_slab_ref is not None else prompt

            payload: Dict[str, Any] = {
                "model": model_id,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": wire_prompt},
                ],
                "temperature": 0.2,
                "max_tokens": max_toks,
                "stream": False,
                "kv_bits": 4,
                "kv_group_size": 64,
            }
            if shared_slab_ref is not None:
                payload["x_wbc_zero_copy_slab"] = shared_slab_ref
            try:
                req = urllib.request.Request(
                    endpoint,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                    if resp.status == 200:
                        data = json.loads(resp.read().decode("utf-8", errors="replace"))
                        choices = data.get("choices", [])
                        if choices:
                            msg = choices[0].get("message", {})
                            content = strip_llm_fences_and_thoughts((msg.get("content") or "").strip())
                            if content:
                                if _is_backend_error_response(content):
                                    logger.debug(
                                        f"Local Metal daemon {model_id} ({endpoint}) returned backend error payload: {content[:160]}"
                                    )
                                    continue
                                _clear_daemon_circuit_breaker(model_id)
                                return model_id, content
            except Exception as e:
                _trip_daemon_circuit_breaker(model_id)
                logger.debug(f"Local Metal daemon {model_id} ({endpoint}) tripped circuit breaker: {e}")

        return None, None

    async def scout(
        self,
        target_path: Union[str, Path],
        query: str = "Analyze this file, identify any errors or anomalies, and extract key functions/logic.",
        max_bytes: int = 500_000,
        record_shield: bool = True,
        budget: str = "auto",
        max_tokens: Optional[int] = None,
    ) -> ScoutResult:
        """
        Execute an on-device scout run on the target file/directory.
        """
        start_time = time.perf_counter()
        run_id = ""
        run_ended = False
        try:
            from whole_body_compute.local.run_events import record_local_run_start

            initial_model = str(
                getattr(self, "model_name", None)
                or getattr(getattr(self, "engine", None), "model_name", "local_scout")
            )
            run_id = record_local_run_start(
                role="Prose/Log Scout",
                task_type="scout",
                model=initial_model,
                engine="local_scout",
                mode="live",
                summary=f"Scout {Path(str(target_path)).name}",
                workspace=str(target_path),
            )
        except Exception:
            run_id = ""

        def _end_run_once(
            *,
            status: str,
            latency_ms: float,
            valid_guardrail: bool,
            tokens_saved_est: int,
            detail_ref: dict[str, Any],
            model: str | None = None,
        ) -> None:
            nonlocal run_ended
            if not run_id or run_ended:
                return
            run_ended = True
            try:
                from whole_body_compute.local.run_events import record_local_run_end

                record_local_run_end(
                    run_id,
                    status=status,
                    latency_ms=latency_ms,
                    valid_guardrail=valid_guardrail,
                    tokens_saved_est=tokens_saved_est,
                    model=model,
                    detail_ref=detail_ref,
                )
            except Exception:
                pass

        docker_tmp_root: Path | None = None
        effective_target: Union[str, Path] = target_path
        is_docker_target = isinstance(target_path, str) and target_path.strip().startswith("docker://")
        if is_docker_target:
            staged_path, docker_tmp_root, docker_err_code, docker_err_msg, is_docker_dir = (
                _fetch_docker_target_via_exec(str(target_path))
            )
            if docker_err_code or staged_path is None:
                err_text = docker_err_msg or f"Docker scout failed ({docker_err_code})"
                _end_run_once(
                    status="error",
                    latency_ms=round((time.perf_counter() - start_time) * 1000.0, 2),
                    valid_guardrail=False,
                    tokens_saved_est=0,
                    detail_ref={
                        "target": str(target_path),
                        "model": "local_scout",
                        "ingress_mode": "docker_error",
                        "findings_preview": "",
                        "error": err_text,
                    },
                )
                return ScoutResult(
                    target=str(target_path),
                    query=query,
                    findings="",
                    input_tokens_est=0,
                    output_tokens=0,
                    tokens_saved=0,
                    savings_pct=0.0,
                    duration_seconds=round(time.perf_counter() - start_time, 3),
                    model_name="local_scout",
                    is_local=True,
                    error=err_text,
                    budget=budget,
                )
            if is_docker_dir:
                try:
                    listing_text = staged_path.read_text(encoding="utf-8", errors="replace")
                    in_tok = max(1, estimate_tokens(listing_text))
                    dir_findings = (
                        f"### Container Directory Listing (`{target_path}`)\n"
                        f"{listing_text}"
                    )
                    out_tok = max(1, estimate_tokens(dir_findings))
                    saved_tok = max(0, in_tok - out_tok)
                    dur_s = round(time.perf_counter() - start_time, 4)
                    _end_run_once(
                        status="pass",
                        latency_ms=round(dur_s * 1000.0, 2),
                        valid_guardrail=True,
                        tokens_saved_est=saved_tok,
                        model="deterministic-docker-dir [sub-15ms]",
                        detail_ref={
                            "target": str(target_path),
                            "model": "deterministic-docker-dir [sub-15ms]",
                            "ingress_mode": "docker_exec_find",
                            "findings_preview": dir_findings[:240],
                        },
                    )
                    return ScoutResult(
                        target=str(target_path),
                        query=query,
                        findings=dir_findings,
                        input_tokens_est=in_tok,
                        output_tokens=out_tok,
                        tokens_saved=saved_tok,
                        savings_pct=round((saved_tok / max(1, in_tok)) * 100.0, 1),
                        duration_seconds=dur_s,
                        model_name="deterministic-docker-dir [sub-15ms]",
                        is_local=True,
                        ingress_mode="docker_exec_find",
                        budget=budget,
                    )
                finally:
                    if docker_tmp_root is not None:
                        shutil.rmtree(docker_tmp_root, ignore_errors=True)
            effective_target = staged_path

        try:
            res = await self._scout_impl(
                target_path=effective_target,
                query=query,
                max_bytes=max_bytes,
                record_shield=record_shield,
                budget=budget,
                max_tokens=max_tokens,
                _end_run_cb=_end_run_once,
            )
            if is_docker_target:
                res.target = str(target_path)
                try:
                    from whole_body_compute.redaction import redact_secrets

                    if res.findings:
                        res.findings = redact_secrets(res.findings)
                except Exception:
                    pass
            return res
        except Exception as exc:
            _end_run_once(
                status="error",
                latency_ms=round((time.perf_counter() - start_time) * 1000.0, 2),
                valid_guardrail=False,
                tokens_saved_est=0,
                detail_ref={
                    "target": str(target_path),
                    "model": str(
                        getattr(self, "model_name", None)
                        or getattr(getattr(self, "engine", None), "model_name", "local_scout")
                    ),
                    "ingress_mode": "exception",
                    "findings_preview": "",
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )
            raise
        finally:
            if docker_tmp_root is not None:
                shutil.rmtree(docker_tmp_root, ignore_errors=True)

    async def _scout_impl(
        self,
        target_path: Union[str, Path],
        query: str = "Analyze this file, identify any errors or anomalies, and extract key functions/logic.",
        max_bytes: int = 500_000,
        record_shield: bool = True,
        budget: str = "auto",
        max_tokens: Optional[int] = None,
        _end_run_cb: Any = None,
    ) -> ScoutResult:
        """Inner implementation for `scout`."""
        start_time = time.perf_counter()
        resolved_budget, resolved_max_chars = resolve_scout_budget(
            target_path,
            query,
            budget=budget,
            max_tokens=max_tokens,
        )
        raw_content: str = ""
        cached_rg_signals: Any = None
        cached_rg_feats: Any = None

        def _get_or_build_reflex_features(fallback_lines: int = 0) -> tuple[Any, Any]:
            nonlocal cached_rg_signals, cached_rg_feats
            if cached_rg_feats is not None:
                return cached_rg_signals, cached_rg_feats
            from whole_body_compute.local.reflex_gate import (
                build_structural_signals,
                embed_for_reflex_gate,
            )

            t_str = str(target_path)
            is_log_or_test = bool(
                self._is_log_or_trace(raw_content[:2048] if raw_content else "", t_str)
                or Path(t_str).name.lower().startswith("test_")
                or Path(t_str).name.lower().endswith(("_test.py", ".test.ts", ".test.tsx", ".spec.ts", ".spec.js"))
                or "/tests/" in t_str.replace("\\", "/").lower()
                or t_str.replace("\\", "/").lower().startswith("tests/")
            )
            eff_lines = (
                max(1, raw_content.count("\n") + 1)
                if raw_content
                else max(1, int(fallback_lines))
            )
            cached_rg_signals = build_structural_signals(
                target_path=t_str,
                raw_content=raw_content,
                query_or_hint=query,
                file_lines=eff_lines,
                is_test_or_log=is_log_or_test,
                supervisor=default_supervisor,
            )
            cached_rg_feats = embed_for_reflex_gate(
                f"{Path(t_str).suffix} | {query}",
                signals=cached_rg_signals,
            )
            return cached_rg_signals, cached_rg_feats

        def _record_and_return(result: ScoutResult) -> ScoutResult:
            result.budget = resolved_budget
            result.max_chars = resolved_max_chars
            if (
                result.error is None
                and result.findings
                and (resolved_budget == "compact" or max_tokens is not None)
                and len(result.findings) > resolved_max_chars
            ):
                result.findings = result.findings[:resolved_max_chars]
                result.output_tokens = estimate_tokens(result.findings)
                if result.input_tokens_est > 0:
                    result.tokens_saved = max(0, result.input_tokens_est - result.output_tokens)
                    result.savings_pct = round(
                        (result.tokens_saved / max(1, result.input_tokens_est)) * 100, 1
                    )
            effective_error = result.error
            if effective_error is None and _is_backend_error_response(result.findings):
                effective_error = (result.findings or "").strip()[:300]
                result.error = effective_error
                result.tokens_saved = 0
                result.savings_pct = 0.0

            capped_raw = max(0, int(result.input_tokens_est or 0))
            comp_out = max(1, int(result.output_tokens or 0))
            capped_saved = 0
            if effective_error is None and capped_raw > 0:
                try:
                    from whole_body_compute.shield import get_harness_file_token_ceiling

                    harness_ceiling = get_harness_file_token_ceiling()
                    capped_raw = min(harness_ceiling, capped_raw)
                except Exception:
                    pass
                capped_saved = max(0, capped_raw - comp_out)

            try:
                from whole_body_compute.local.telemetry import record_hybrid_step

                record_hybrid_step(
                    stage="local_scout",
                    model_name=result.model_name,
                    is_local=result.is_local,
                    duration_ms=int(result.duration_seconds * 1000),
                    input_tokens=result.input_tokens_est,
                    output_tokens=result.output_tokens,
                    tokens_saved=capped_saved,
                    savings_pct=result.savings_pct,
                    ingress_latency_ms=result.read_latency_ms,
                    success=(effective_error is None),
                    target=str(target_path),
                )
            except Exception:
                pass
            try:
                is_speculative_bg = wbc_bool_env("WBC_SPECULATIVE_PRESCOUT")
                if (
                    record_shield
                    and not is_speculative_bg
                    and effective_error is None
                    and capped_saved > 0
                ):
                    from whole_body_compute.shield import record_shield_event

                    scout_action_mode = (
                        "reflex_graduated_escalate"
                        if result.ingress_mode == "airlock_reflex_escalate"
                        else ("warm_cache" if result.ingress_mode == "warm_digest_cache" else "local_exec")
                    )
                    record_shield_event(
                        event_type="local_metal_scout",
                        target=str(target_path),
                        raw_tokens_est=capped_raw,
                        compressed_tokens_est=comp_out,
                        tokens_saved=capped_saved,
                        secrets_blocked=0,
                        latency_ms=round(float(result.duration_seconds) * 1000.0, 2),
                        action_mode=scout_action_mode,
                    )  # [direct-edit]
            except Exception:
                pass
            try:
                from whole_body_compute.local.supervisor import default_supervisor

                default_supervisor.maybe_opportunistic_reap()
            except Exception:
                pass
            try:
                if (
                    record_shield
                    and not wbc_bool_env("WBC_SPECULATIVE_PRESCOUT")
                    and effective_error is None
                    and (
                        not os.environ.get("PYTEST_CURRENT_TEST")
                        or wbc_bool_env("WBC_ENABLE_REFLEX_GATE_IN_TESTS")
                        or wbc_env("WBC_DATA_DIR", strip=True) is not None
                    )
                ):
                    from whole_body_compute.local.reflex_gate import (
                        get_default_reflex_gate,
                        resolve_repo_key,
                    )

                    t_str = str(target_path)
                    _, feats = _get_or_build_reflex_features(
                        fallback_lines=max(1, int(result.input_tokens_est // 8)),
                    )
                    get_default_reflex_gate().record_pending_scout(
                        target_path=t_str,
                        features=feats,
                        repo_key=resolve_repo_key(t_str),
                    )
            except Exception:
                pass
            if _end_run_cb is not None:
                _end_run_cb(
                    status=("pass" if effective_error is None else "error"),
                    latency_ms=round(float(result.duration_seconds) * 1000.0, 2),
                    valid_guardrail=(effective_error is None),
                    tokens_saved_est=capped_saved,
                    model=result.model_name,
                    detail_ref={
                        "target": str(target_path),
                        "model": result.model_name,
                        "ingress_mode": result.ingress_mode,
                        "findings_preview": (result.findings or "")[:4000],
                        "error": effective_error or "",
                    },
                )
            return result

        read_start = time.perf_counter()
        try:
            raw_content, file_size, truncated = self.read_target_content(
                target_path, max_bytes=max_bytes, query=query
            )
            read_latency_ms = round((time.perf_counter() - read_start) * 1000.0, 3)
        except FileNotFoundError:
            duration = time.perf_counter() - start_time
            suggestions = self._find_similar_files(target_path)
            err_msg = f"[Error] File not found: {target_path} (Target path does not exist)"
            findings_lines = [err_msg]
            if suggestions:
                findings_lines.append("Did you mean one of these existing files?")
                for s in suggestions:
                    findings_lines.append(f"  - {s}")
            findings_text = "\n".join(findings_lines)
            return _record_and_return(
                ScoutResult(
                    target=str(target_path),
                    query=query,
                    findings=findings_text,
                    input_tokens_est=0,
                    output_tokens=estimate_tokens(findings_text),
                    tokens_saved=0,
                    savings_pct=0.0,
                    duration_seconds=round(duration, 3),
                    model_name=self.engine.model_name,
                    is_local=False,
                    read_latency_ms=0.0,
                    error=err_msg,
                )
            )
        except Exception as e:
            duration = time.perf_counter() - start_time
            err_msg = f"[Error] {e}"
            return _record_and_return(
                ScoutResult(
                    target=str(target_path),
                    query=query,
                    findings=err_msg,
                    input_tokens_est=0,
                    output_tokens=estimate_tokens(err_msg),
                    tokens_saved=0,
                    savings_pct=0.0,
                    duration_seconds=round(duration, 3),
                    model_name=self.engine.model_name,
                    is_local=False,
                    read_latency_ms=0.0,
                    error=err_msg,
                )
            )

        raw_input_tokens = estimate_tokens(raw_content)
        target_suffix = Path(str(target_path)).suffix.lower()

        # Tiny-File Instant Bypass (<1ms vs 2.3s): never invoke an LLM on small data/config files (<= 400 tokens)
        if (
            raw_content.strip()
            and raw_input_tokens <= 400
            and target_suffix in {".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".env", ".csv", ".txt", ".md"}
            and not self._is_log_or_trace(raw_content, str(target_path))
            and not wbc_bool_env("WBC_DISABLE_TINY_SCOUT_BYPASS")
        ):
            duration = time.perf_counter() - start_time
            compact_body = f"### Direct File Pass-Through (`{Path(str(target_path)).name}`, {raw_input_tokens} tok)\n```\n{raw_content.strip()}\n```"
            out_tok = estimate_tokens(compact_body)
            return _record_and_return(
                ScoutResult(
                    target=str(target_path),
                    query=query,
                    findings=compact_body,
                    input_tokens_est=raw_input_tokens,
                    output_tokens=out_tok,
                    tokens_saved=max(0, raw_input_tokens - out_tok),
                    savings_pct=0.0,
                    duration_seconds=round(duration, 4),
                    model_name="deterministic-tiny-bypass [sub-1ms]",
                    is_local=True,
                    read_latency_ms=read_latency_ms,
                    ingress_mode="tiny_file_bypass",
                )
            )

        # Check Warm Content-Hash + Query Digest Cache (<1ms repeat turnaround) # [direct-edit]
        from whole_body_compute.shield import get_default_shield_db_path

        cache_key = _build_scout_cache_key(raw_content, query, resolved_budget, resolved_max_chars)
        def_cache_key = _build_scout_cache_key(raw_content, "::default", resolved_budget, resolved_max_chars)

        mem_cache = getattr(self.__class__, "_WARM_DIGEST_CACHE", None)
        if mem_cache is None:
            mem_cache = {}
            setattr(self.__class__, "_WARM_DIGEST_CACHE", mem_cache)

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
            except Exception:
                pass

        if cached_entry is not None and _is_backend_error_response(cached_entry.get("findings")):
            cached_entry = None
            mem_cache.pop(cache_key, None)
            mem_cache.pop(def_cache_key, None)

        _skip_jsonl_log_airlock = self._is_jsonl_semantic_query(str(target_path), query)

        if (
            cached_entry is not None
            and _skip_jsonl_log_airlock
            and "deterministic-log-airlock" in str(cached_entry.get("model_name", ""))
        ):
            cached_entry = None

        if cached_entry is not None and (
            not (raw_content.strip() and self._is_log_or_trace(raw_content, str(target_path)))
            or "deterministic-log-airlock" in str(cached_entry.get("model_name", ""))
        ):
            duration = time.perf_counter() - start_time
            base_m = str(cached_entry["model_name"]).replace(" [warm-cache]", "")
            return _record_and_return(
                ScoutResult(
                    target=str(target_path),
                    query=query,
                    findings=cached_entry["findings"],
                    input_tokens_est=cached_entry["input_tokens_est"],
                    output_tokens=cached_entry["output_tokens"],
                    tokens_saved=cached_entry["tokens_saved"],
                    savings_pct=cached_entry["savings_pct"],
                    duration_seconds=round(duration, 4),
                    model_name=f"{base_m} [warm-cache]",
                    is_local=cached_entry["is_local"],
                    read_latency_ms=read_latency_ms,
                    ingress_mode="warm_digest_cache",
                )
            )

        def _cache_and_record(result: ScoutResult) -> ScoutResult:
            if (
                result.error is None
                and result.findings
                and not _is_backend_error_response(result.findings)
            ):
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
                    db_p = get_default_shield_db_path()
                    resolved_file_path: Optional[str] = None
                    file_mtime_ns: Optional[int] = None
                    file_size_bytes: Optional[int] = None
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
                                    target_path, file_mtime_ns, file_size, query_scope
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                                """,
                                (
                                    ck,
                                    result.findings,
                                    result.model_name,
                                    int(result.input_tokens_est),
                                    int(result.output_tokens),
                                    int(result.tokens_saved),
                                    float(result.savings_pct),
                                    1 if result.is_local else 0,
                                    now_ts,
                                    resolved_file_path,
                                    file_mtime_ns,
                                    file_size_bytes,
                                    q_scope,
                                ),
                            )
                        conn.commit()
                except Exception:
                    pass
            return _record_and_return(result)

        # Deterministic JSONL / Transcript Digest: return structured summary (user requests,
        # final replies, errors, tool counts) without feeding raw JSONL lines to the LLM.
        target_name_low = Path(str(target_path)).name.lower()
        is_jsonl_target = Path(str(target_path)).suffix.lower() == ".jsonl"
        is_transcript_name = "transcript" in target_name_low
        if (
            raw_content.strip()
            and is_jsonl_target
            and (is_transcript_name or not _skip_jsonl_log_airlock)
        ):
            jsonl_digest = self._build_jsonl_digest(
                raw_content,
                str(target_path),
                max_chars=min(resolved_max_chars, 10_000),
            )
            output_tokens = estimate_tokens(jsonl_digest)
            tokens_saved = max(0, raw_input_tokens - output_tokens)
            savings_pct = round((tokens_saved / max(1, raw_input_tokens)) * 100, 1)
            duration = time.perf_counter() - start_time
            return _cache_and_record(
                ScoutResult(
                    target=str(target_path),
                    query=query,
                    findings=jsonl_digest,
                    input_tokens_est=raw_input_tokens,
                    output_tokens=output_tokens,
                    tokens_saved=tokens_saved,
                    savings_pct=savings_pct,
                    duration_seconds=round(duration, 4),
                    model_name="deterministic-jsonl-digest [sub-5ms]",
                    is_local=True,
                    read_latency_ms=read_latency_ms,
                    ingress_mode="airlock_jsonl_digest",
                )
            )

        # Deterministic Airlock chunk selection (eliminates Donut-Hole middle truncation)
        selected_content, chunk_truncated, selected_markers = self.select_deterministic_chunks(
            raw_content,
            str(target_path),
            query,
            max_chars=resolved_max_chars,
            budget=resolved_budget,
        )
        truncated = truncated or chunk_truncated
        input_tokens = max(raw_input_tokens, estimate_tokens(selected_content))

        # Deterministic Log Airlock Pre-Filter: For non-empty log/trace files, return the
        # lossless <5ms structured incident metadata + verbatim error lines + deduplicated windows
        # immediately without waiting on LLM prose generation (which can drop exact IDs).
        if (
            raw_content.strip()
            and self._is_log_or_trace(raw_content, str(target_path))
            and not _skip_jsonl_log_airlock
        ):
            output_tokens = estimate_tokens(selected_content)
            tokens_saved = max(0, input_tokens - output_tokens)
            savings_pct = round((tokens_saved / max(1, input_tokens)) * 100, 1)
            duration = time.perf_counter() - start_time
            return _cache_and_record(
                ScoutResult(
                    target=str(target_path),
                    query=query,
                    findings=selected_content,
                    input_tokens_est=input_tokens,
                    output_tokens=output_tokens,
                    tokens_saved=tokens_saved,
                    savings_pct=savings_pct,
                    duration_seconds=round(duration, 4),
                    model_name="deterministic-log-airlock [sub-5ms]",
                    is_local=True,
                    read_latency_ms=read_latency_ms,
                    ingress_mode="airlock_log_prefilter",
                )
            )

        # Thermal Safeguard: If ThermalSupervisor reports active throttling, skip LLM prose
        # generation immediately and return the deterministic .pyi skeleton + scored AST slices /
        # trace_parser digest in <5ms.
        if self._is_thermally_throttled():
            output_tokens = estimate_tokens(selected_content)
            tokens_saved = max(0, input_tokens - output_tokens)
            savings_pct = round((tokens_saved / max(1, input_tokens)) * 100, 1)
            duration = time.perf_counter() - start_time
            return _record_and_return(
                ScoutResult(
                    target=str(target_path),
                    query=query,
                    findings=selected_content,
                    input_tokens_est=input_tokens,
                    output_tokens=output_tokens,
                    tokens_saved=tokens_saved,
                    savings_pct=savings_pct,
                    duration_seconds=round(duration, 4),
                    model_name=self._classify_airlock_bypass_tag(),
                    is_local=True,
                    read_latency_ms=read_latency_ms,
                    ingress_mode="airlock_deterministic",
                )
            )

        # Phase 3 SpinalReflexGate Fast-Path: When graduated (>=95% CV) and confident that an LLM
        # prose summary will lose exact code detail (`graduated_escalate`), bypass slow local LLM
        # generation and return expanded verbatim AST slices in <5ms.
        try:
            from whole_body_compute.procedural_telemetry import get_wbc_data_dir

            if (
                not os.environ.get("PYTEST_CURRENT_TEST")
                or wbc_bool_env("WBC_ENABLE_REFLEX_GATE_IN_TESTS")
                or wbc_env("WBC_DATA_DIR", strip=True) is not None
            ) and (get_wbc_data_dir() / "reflex_gates.sqlite").is_file():
                from whole_body_compute.local.reflex_gate import (
                    get_default_reflex_gate,
                    resolve_repo_key,
                )

                t_str = str(target_path)
                _, rg_feats = _get_or_build_reflex_features(
                    fallback_lines=max(1, raw_content.count("\n") + 1),
                )
                rg_dec = get_default_reflex_gate().predict(
                    "recon_scout_sufficiency",
                    rg_feats,
                    repo_key=resolve_repo_key(t_str),
                    sample_key=t_str,
                )
                if rg_dec.reason == "graduated_escalate":
                    rg_max_chars = (
                        resolved_max_chars
                        if (resolved_budget == "compact" or max_tokens is not None)
                        else max(resolved_max_chars, 24_000)
                    )
                    expanded_chunks, _, _ = self.select_deterministic_chunks(
                        raw_content,
                        t_str,
                        query,
                        max_chars=rg_max_chars,
                        budget=resolved_budget,
                    )
                    output_tokens = estimate_tokens(expanded_chunks)
                    tokens_saved = max(0, input_tokens - output_tokens)
                    savings_pct = round((tokens_saved / max(1, input_tokens)) * 100, 1)
                    duration = time.perf_counter() - start_time
                    return _record_and_return(
                        ScoutResult(
                            target=t_str,
                            query=query,
                            findings=expanded_chunks,
                            input_tokens_est=input_tokens,
                            output_tokens=output_tokens,
                            tokens_saved=tokens_saved,
                            savings_pct=savings_pct,
                            duration_seconds=round(duration, 4),
                            model_name="deterministic-airlock [reflex-gate-escalate]",
                            is_local=True,
                            read_latency_ms=read_latency_ms,
                            ingress_mode="airlock_reflex_escalate",
                        )
                    )
        except Exception:
            pass

        _structured_code_exts = {
            ".py", ".pyi", ".ts", ".tsx", ".js", ".jsx", ".rs", ".go",
            ".c", ".cpp", ".h", ".hpp", ".java", ".kt", ".swift",
            ".json", ".yaml", ".yml", ".toml", ".sql", ".sh",
        }
        _default_structural_queries = {
            "",
            "summarize key structure and findings",
            "analyze this file, identify any errors or anomalies, and extract key functions/logic.",
            "extract key functions and classes",
            "list functions and classes",
            "outline",
            "skeleton",
        }
        is_default_structural_scan = query.strip().lower() in _default_structural_queries
        if (
            is_default_structural_scan
            and target_suffix in _structured_code_exts
            and not wbc_bool_env("WBC_SCOUT_FORCE_LLM")
            and not wbc_bool_env("WBC_SCOUT_FORCE_OLLAMA")
        ):
            if selected_content:
                ast_header = (
                    f"### Recon Diagnosis for `{Path(str(target_path)).name}`\n"
                    f"- Matched Symbols/Frames: {', '.join(selected_markers[:8]) if selected_markers else 'Full scan'}\n\n"
                )
                ast_body_cap = max(200, resolved_max_chars - len(ast_header))
                ast_findings = f"{ast_header}{selected_content[:ast_body_cap]}"
            else:
                ast_findings = self._heuristic_extract(
                    raw_content,
                    str(target_path),
                    query,
                    max_chars=resolved_max_chars,
                    budget=resolved_budget,
                )
            output_tokens = estimate_tokens(ast_findings)
            tokens_saved = max(0, input_tokens - output_tokens)
            savings_pct = round((tokens_saved / max(1, input_tokens)) * 100, 1)
            duration = time.perf_counter() - start_time
            return _cache_and_record(
                ScoutResult(
                    target=str(target_path),
                    query=query,
                    findings=ast_findings,
                    input_tokens_est=input_tokens,
                    output_tokens=output_tokens,
                    tokens_saved=tokens_saved,
                    savings_pct=savings_pct,
                    duration_seconds=round(duration, 4),
                    model_name="deterministic-ast-airlock [sub-10ms]",
                    is_local=True,
                    read_latency_ms=read_latency_ms,
                    ingress_mode="airlock_ast_prefilter",
                )
            )

        # Tier-0 Apple Silicon ANE + AMX Zero-LLM Semantic Retrieval (<10ms vs 2-38s cold Ollama):
        # When warm :9379/:9380 Metal daemons are offline and the user hasn't forced generative synthesis,
        # rank code/doc windows on ANE (NLEmbedding, 0% GPU contention) + AMX (Accelerate cblas_sgemv).
        _any_metal_daemon_warm = (
            self._is_port_open("127.0.0.1", 9379, timeout=0.015)
            or self._is_port_open("127.0.0.1", 9380, timeout=0.015)
        )
        if (
            not _any_metal_daemon_warm
            and not wbc_bool_env("WBC_SCOUT_SYNTHESIZE")
            and not wbc_bool_env("WBC_SCOUT_FORCE_LLM")
            and not wbc_bool_env("WBC_SCOUT_FORCE_OLLAMA")
            and os.environ.get("PYTEST_CURRENT_TEST") is None
            and raw_content.strip()
        ):
            ane_findings = self._ane_amx_semantic_rank_windows(
                raw_content=raw_content,
                target_path=str(target_path),
                query=query,
                selected_content=selected_content,
                selected_markers=selected_markers,
                top_k=2 if resolved_budget == "compact" else 4,
                max_chars=resolved_max_chars,
            )
            if ane_findings:
                output_tokens = estimate_tokens(ane_findings)
                tokens_saved = max(0, input_tokens - output_tokens)
                savings_pct = round((tokens_saved / max(1, input_tokens)) * 100, 1)
                duration = time.perf_counter() - start_time
                return _cache_and_record(
                    ScoutResult(
                        target=str(target_path),
                        query=query,
                        findings=ane_findings,
                        input_tokens_est=input_tokens,
                        output_tokens=output_tokens,
                        tokens_saved=tokens_saved,
                        savings_pct=savings_pct,
                        duration_seconds=round(duration, 4),
                        model_name="apple-silicon-ane-amx [sub-10ms]",
                        is_local=True,
                        read_latency_ms=read_latency_ms,
                        ingress_mode="ane_amx_zero_llm",
                    )
                )

        # Formulate prompt using deterministic chunks
        truncation_note = " [Airlock selective slice]" if truncated else ""
        resolved_path = Path(os.path.expanduser(str(target_path))).resolve()
        budget_hint = (
            f" Keep output compact (<= ~{max(100, resolved_max_chars // 4)} tokens) with exact Symbol [Lstart-Lend] anchors."
            if resolved_budget == "compact"
            else ""
        )
        prompt = (
            f"Objective: {query}\n\n"
            f"Target: {resolved_path}{truncation_note} ({file_size} bytes, ~{input_tokens} tokens)\n\n"
            f"```\n{selected_content}\n```\n\n"
            f"Provide: 1) Direct Summary / Answer to Objective, 2) Key Symbols & Line Ranges, 3) Concrete Findings & Details (do not invent errors or bugs if none exist).{budget_hint}"
        )

        # 1. Check Direct Local Metal Daemons (:9380 gemma4-26b/specialist-router & :9379 voicefi-coder-mlx) # [direct-edit]
        _prose_log_flag = self._is_prose_or_log_target(
            raw_content or selected_content, str(target_path)
        )
        _ctx_tok = _SCOUT_PROSE_LOG_CTX.set(_prose_log_flag)
        try:
            metal_params = inspect.signature(self._query_local_metal_daemons).parameters
            accepts_budget_kw = (
                ("budget" in metal_params and "max_tokens" in metal_params)
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in metal_params.values())
            )
        except (TypeError, ValueError):
            accepts_budget_kw = False
        try:
            if accepts_budget_kw:
                metal_model, metal_findings = self._query_local_metal_daemons(
                    prompt,
                    self.DEFAULT_SCOUT_INSTRUCTIONS,
                    budget=resolved_budget,
                    max_tokens=max_tokens,
                )
            else:
                metal_model, metal_findings = self._query_local_metal_daemons(
                    prompt, self.DEFAULT_SCOUT_INSTRUCTIONS
                )
        finally:
            _SCOUT_PROSE_LOG_CTX.reset(_ctx_tok)
        if metal_findings:
            output_tokens = estimate_tokens(metal_findings)
            tokens_saved = max(0, input_tokens - output_tokens)
            savings_pct = round((tokens_saved / max(1, input_tokens)) * 100, 1)
            duration = time.perf_counter() - start_time
            return _cache_and_record(
                ScoutResult(
                    target=str(target_path),
                    query=query,
                    findings=metal_findings,
                    input_tokens_est=input_tokens,
                    output_tokens=output_tokens,
                    tokens_saved=tokens_saved,
                    savings_pct=savings_pct,
                    duration_seconds=round(duration, 2),
                    model_name=f"metal/{metal_model}",
                    is_local=True,
                    read_latency_ms=read_latency_ms,
                    ingress_mode="unified_ram",
                )
            )

        # 1b. AST-First Code & Structured-File Airlock (<10ms vs 3-4s Ollama prose generation):
        # When warm :9379 MLX is offline, never stall 3-4s in Ollama on tiny files or structured source code
        # where deterministic AST chunking + .pyi contracts preserve 100% exact symbols & line numbers.
        _structured_code_exts = {
            ".py", ".pyi", ".ts", ".tsx", ".js", ".jsx", ".rs", ".go",
            ".c", ".cpp", ".h", ".hpp", ".java", ".kt", ".swift",
            ".json", ".yaml", ".yml", ".toml", ".sql", ".sh",
        }
        if (
            not wbc_bool_env("WBC_SCOUT_FORCE_OLLAMA")
            and (raw_input_tokens <= 600 or target_suffix in _structured_code_exts)
        ):
            if selected_content:
                ast_header = (
                    f"### Recon Diagnosis for `{Path(str(target_path)).name}`\n"
                    f"- Matched Symbols/Frames: {', '.join(selected_markers[:8]) if selected_markers else 'Full scan'}\n\n"
                )
                ast_body_cap = max(200, resolved_max_chars - len(ast_header))
                ast_findings = f"{ast_header}{selected_content[:ast_body_cap]}"
            else:
                ast_findings = self._heuristic_extract(
                    raw_content,
                    str(target_path),
                    query,
                    max_chars=resolved_max_chars,
                    budget=resolved_budget,
                )
            output_tokens = estimate_tokens(ast_findings)
            tokens_saved = max(0, input_tokens - output_tokens)
            savings_pct = round((tokens_saved / max(1, input_tokens)) * 100, 1)
            duration = time.perf_counter() - start_time
            return _cache_and_record(
                ScoutResult(
                    target=str(target_path),
                    query=query,
                    findings=ast_findings,
                    input_tokens_est=input_tokens,
                    output_tokens=output_tokens,
                    tokens_saved=tokens_saved,
                    savings_pct=savings_pct,
                    duration_seconds=round(duration, 4),
                    model_name="deterministic-ast-airlock [sub-10ms]",
                    is_local=True,
                    read_latency_ms=read_latency_ms,
                    ingress_mode="airlock_ast_prefilter",
                )
            )

        # 2. Check local Ollama instance
        ollama_model, ollama_findings = self._query_ollama(prompt, self.DEFAULT_SCOUT_INSTRUCTIONS)
        if ollama_findings:
            output_tokens = estimate_tokens(ollama_findings)
            tokens_saved = max(0, input_tokens - output_tokens)
            savings_pct = round((tokens_saved / max(1, input_tokens)) * 100, 1)
            duration = time.perf_counter() - start_time

            return _cache_and_record(
                ScoutResult(
                    target=str(target_path),
                    query=query,
                    findings=ollama_findings,
                    input_tokens_est=input_tokens,
                    output_tokens=output_tokens,
                    tokens_saved=tokens_saved,
                    savings_pct=savings_pct,
                    duration_seconds=round(duration, 2),
                    model_name=f"ollama/{ollama_model}",
                    is_local=True,
                    read_latency_ms=read_latency_ms,
                    ingress_mode="unified_ram",
                )
            )

        # 3. If local model weights are present and LiteRT is ready, execute on-device
        if self.engine.is_installed and self.engine.model_exists:
            try:
                findings = await self.engine.chat_text(
                    prompt=prompt,
                    system_instructions=self.DEFAULT_SCOUT_INSTRUCTIONS,
                    tools=[],
                )
                output_tokens = estimate_tokens(findings)
                tokens_saved = max(0, input_tokens - output_tokens)
                savings_pct = round((tokens_saved / max(1, input_tokens)) * 100, 1)
                duration = time.perf_counter() - start_time

                return _cache_and_record(
                    ScoutResult(
                        target=str(target_path),
                        query=query,
                        findings=findings,
                        input_tokens_est=input_tokens,
                        output_tokens=output_tokens,
                        tokens_saved=tokens_saved,
                        savings_pct=savings_pct,
                        duration_seconds=round(duration, 2),
                        model_name=self.engine.model_name,
                        is_local=True,
                        read_latency_ms=read_latency_ms,
                        ingress_mode="unified_ram",
                    )
                )
            except Exception as e:
                logger.warning(
                    f"Local scout execution error: {e}. Falling back to heuristic extraction."
                )

        # 4. Fallback / Fast Deterministic Rule-Based Scout
        duration = time.perf_counter() - start_time
        simulated_findings = self._heuristic_extract(
            raw_content,
            str(target_path),
            query,
            max_chars=resolved_max_chars,
            budget=resolved_budget,
        )
        output_tokens = estimate_tokens(simulated_findings)
        tokens_saved = max(0, input_tokens - output_tokens)
        savings_pct = round((tokens_saved / max(1, input_tokens)) * 100, 1)

        note = ""
        if not self.engine.model_exists:
            note = f"\n(Heuristic mode: model weights not found at {self.engine.model_path})"

        return _cache_and_record(
            ScoutResult(
                target=str(target_path),
                query=query,
                findings=simulated_findings + note,
                input_tokens_est=input_tokens,
                output_tokens=output_tokens,
                tokens_saved=tokens_saved,
                savings_pct=savings_pct,
                duration_seconds=round(duration, 3),
                model_name=f"{self.engine.model_name} [heuristic]",
                is_local=False,
                read_latency_ms=read_latency_ms,
                ingress_mode="unified_ram",
            )
        )

    def _query_ollama(self, prompt: str, system_prompt: str) -> tuple[Optional[str], Optional[str]]:
        """Query local Ollama instance with auto-discovery and thermal safety guard."""
        if self._is_thermally_throttled():
            return None, None

        if not self._is_port_open("127.0.0.1", 11434, timeout=0.025):
            return None, None

        base_url = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        preferred = [
            "body-coder:1.5b",
            "voicefi-coder:1.5b",
            "qwen2.5-coder:1.5b",
            "tev1:0.8b",
            "gemma2:2b",
            "llama3.2:1b",
            "tev1:latest",
            "nimble:latest",
        ]
        try:
            from whole_body_compute.local.router import default_router

            route = default_router.resolve_model("scout")
            if route and route.is_local and route.selected_model:
                approved_model = route.selected_model.replace("ollama/", "").strip()
                if approved_model in preferred:
                    preferred.remove(approved_model)
                preferred.insert(0, approved_model)
        except Exception:
            pass

        selected_model = None
        try:
            req = urllib.request.Request(f"{base_url}/api/tags")
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                data = json.loads(resp.read().decode())
                installed = [
                    m.get("name", "")
                    for m in data.get("models", [])
                    if "embed" not in m.get("name", "").lower()
                ]
                for p in preferred:
                    if p in installed:
                        selected_model = p
                        break
                if not selected_model and installed:
                    selected_model = installed[0]
        except Exception:
            return None, None

        if not selected_model:
            return None, None

        keep_alive_val: Union[int, str] = "30m"
        try:
            from whole_body_compute.local.supervisor import default_supervisor
            keep_alive_val = default_supervisor.get_adaptive_keep_alive(selected_model).get(
                "recommended_keep_alive", "30m"
            )
        except Exception:
            keep_alive_val = "5m"

        payload: Dict[str, Any] = {
            "model": selected_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "keep_alive": keep_alive_val,
            "options": {
                "temperature": 0.2,
                "num_predict": 220,
            },
        }
        if "tev1" in selected_model.lower() or "qwen3" in selected_model.lower():
            payload["think"] = False
        try:
            req = urllib.request.Request(
                f"{base_url}/api/chat",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3.5) as resp:
                if resp.status == 200:
                    res = json.loads(resp.read().decode())
                    if "load_duration" in res:
                        try:
                            from whole_body_compute.local.supervisor import default_supervisor
                            default_supervisor.record_model_load_telemetry(
                                model_name=selected_model,
                                load_duration_ms=res["load_duration"] / 1e6,
                                total_duration_ms=res.get("total_duration", 0) / 1e6,
                                runtime="ollama",
                            )
                        except Exception:
                            pass
                    content = res.get("message", {}).get("content", "").strip()
                    if content:
                        return selected_model, content
        except Exception as e:
            logger.debug(f"Ollama scout query error: {e}")
        return None, None

    def _ane_amx_semantic_rank_windows(
        self,
        raw_content: str,
        target_path: str,
        query: str,
        selected_content: str = "",
        selected_markers: Optional[List[str]] = None,
        window_lines: int = 45,
        stride_lines: int = 30,
        top_k: int = 4,
        max_chars: int = 14_000,
    ) -> Optional[str]:
        """
        Zero-LLM Apple Silicon ANE (`NLEmbedding`, 0% GPU contention) + AMX (`Accelerate` `cblas_sgemv`)
        semantic window retriever (`<10ms`) so `body scout` never stalls on cold Ollama model loads.
        """
        try:
            import numpy as np
            from whole_body_compute.local.metal_accel import (
                batch_cosine_similarity,
                get_ane_embedder,
            )
            from whole_body_compute.redaction import redact_secrets

            embedder = get_ane_embedder()
            if embedder is None or not getattr(embedder, "available", False):
                return None

            q_vec = embedder.embed_text(query)
            if q_vec is None:
                return None

            lines = raw_content.splitlines()
            total_lines = len(lines)
            if total_lines == 0:
                return None

            windows: List[Tuple[int, int, str]] = []
            for start_idx in range(0, total_lines, max(10, stride_lines)):
                end_idx = min(total_lines, start_idx + window_lines)
                snippet = "\n".join(lines[start_idx:end_idx]).strip()
                if snippet:
                    windows.append((start_idx + 1, end_idx, snippet))
                if len(windows) >= 96 or end_idx >= total_lines:
                    break

            if not windows:
                return None

            row_vecs = []
            valid_windows: List[Tuple[int, int, str]] = []
            for s_ln, e_ln, snip in windows:
                v = embedder.embed_text(snip[:900])
                if v is not None:
                    row_vecs.append(v)
                    valid_windows.append((s_ln, e_ln, snip))

            if not valid_windows:
                return None

            mat = np.vstack(row_vecs).astype(np.float32, copy=False)
            scores = batch_cosine_similarity(mat, np.asarray(q_vec, dtype=np.float32))
            ranked_indices = list(np.argsort(-scores)[: max(1, top_k)])

            out_blocks = [
                f"### Zero-LLM ANE+AMX Semantic Scout (`{Path(target_path).name}`, {total_lines:,} lines)",
                f"- Query: `{query}`",
            ]
            if selected_markers:
                out_blocks.append(f"- AST/Lexical Anchors: {', '.join(selected_markers[:8])}")
            out_blocks.append("")

            seen_spans: List[Tuple[int, int]] = []
            for r_idx in ranked_indices:
                idx_int = int(r_idx)
                s_ln, e_ln, _ = valid_windows[idx_int]
                if any(not (e_ln < ps or s_ln > pe) for ps, pe in seen_spans):
                    continue
                seen_spans.append((s_ln, e_ln))
                numbered = "\n".join(
                    f"L{ln_no}: {lines[ln_no - 1]}"
                    for ln_no in range(s_ln, e_ln + 1)
                )
                out_blocks.append(
                    f"#### Top Window `L{s_ln}-L{e_ln}` (ANE/AMX cosine `{float(scores[idx_int]):.3f}`)\n"
                    f"```\n{redact_secrets(numbered)}\n```"
                )

            if selected_content and len(seen_spans) < 2:
                out_blocks.append(f"#### Structural Context\n{redact_secrets(selected_content[:4000])}")

            return "\n\n".join(out_blocks)[:max_chars]
        except Exception as exc:
            logger.debug("ANE+AMX semantic scout fallback notice: %s", exc)
            return None

    def _heuristic_extract(
        self,
        content: str,
        path: str,
        query: str,
        max_chars: int = 12_000,
        budget: Optional[str] = None,
    ) -> str:
        """
        Fast deterministic AST / trace_parser extractor when model weights or daemons
        are unavailable. Uses select_deterministic_chunks across the full file.
        """
        chunked, _, markers = self.select_deterministic_chunks(
            content,
            path,
            query,
            max_chars=max_chars,
            budget=budget,
        )
        if chunked:
            header = (
                f"### Recon Diagnosis for `{Path(path).name}`\n"
                f"- Matched Symbols/Frames: {', '.join(markers[:8]) if markers else 'Full scan'}\n\n"
            )
            body_cap = max(200, max_chars - len(header))
            return f"{header}{chunked[:body_cap]}"

        lines = content.splitlines()
        return (
            f"### Recon Summary for `{Path(path).name}`\n"
            f"- Scanned {len(lines)} lines ({len(content)} characters).\n"
            f"- Ready for task: {query}"
        )

    def prewarm(
        self,
        background: bool = True,
        *,
        warm_ollama: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Prewarm the on-device scout engine in Apple Silicon Unified RAM.
        Pings :9379 (voicefi-coder-mlx) and :9380 health endpoints. Only warms an
        explicitly allowlisted tiny WBC Ollama scout model when `warm_ollama=True`
        (or `WBC_PREWARM_OLLAMA=1`), never overriding the user's `OLLAMA_KEEP_ALIVE`.
        # [direct-edit]
        """
        if self._is_thermally_throttled():
            return {"prewarmed": False, "reason": "thermally_throttled"}

        if warm_ollama is None:
            warm_ollama = wbc_bool_env("WBC_PREWARM_OLLAMA")

        def _do_prewarm() -> Dict[str, Any]:
            results: Dict[str, Any] = {"metal_daemons": {}, "ollama": {}}

            model_9380 = (
                "gemma4-26b"
                if is_external_models_drive_mounted()
                else "localbench-specialist-router"
            )
            # 1. Ping :9379 (body-coder-mlx / voicefi-coder-mlx) and :9380 (gemma4-26b or specialist-router)
            for model_id, endpoint in [
                ("body-coder-mlx", "http://127.0.0.1:9379"),
                (model_9380, "http://127.0.0.1:9380"),
            ]:
                try:
                    req = urllib.request.Request(
                        f"{endpoint}/health",
                        headers={"User-Agent": "scout-prewarm"},
                    )
                    with urllib.request.urlopen(req, timeout=0.6) as resp:
                        ok_9379 = resp.status == 200
                        results["metal_daemons"][model_id] = ok_9379
                        if model_id == "body-coder-mlx":
                            results["metal_daemons"]["voicefi-coder-mlx"] = ok_9379
                except Exception:
                    results["metal_daemons"][model_id] = False
                    if model_id == "body-coder-mlx":
                        results["metal_daemons"]["voicefi-coder-mlx"] = False

            # 2. Warm allowlisted tiny WBC Ollama scout model only when explicitly opted in
            if not warm_ollama:
                results["ollama"] = {"skipped": True, "reason": "opt_in_required"}
                return results

            try:
                base_url = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
                req_tags = urllib.request.Request(f"{base_url}/api/tags")
                with urllib.request.urlopen(req_tags, timeout=1.0) as resp:
                    if resp.status == 200:
                        tags_data = json.loads(resp.read().decode())
                        installed = [
                            m.get("name", "")
                            for m in tags_data.get("models", [])
                            if "embed" not in m.get("name", "").lower()
                        ]
                        target_model = None
                        for pref in ("body-coder:1.5b", "voicefi-coder:1.5b", "qwen2.5-coder:1.5b", "gemma2:2b"):
                            if pref in installed:
                                target_model = pref
                                break

                        if not target_model:
                            results["ollama"] = {
                                "skipped": True,
                                "reason": "no_wbc_scout_model_installed",
                            }
                        else:
                            ping_payload: Dict[str, Any] = {
                                "model": target_model,
                                "messages": [],
                            }
                            env_keep_alive = os.environ.get("OLLAMA_KEEP_ALIVE", "").strip()
                            if env_keep_alive:
                                ping_payload["keep_alive"] = env_keep_alive
                            ping_req = urllib.request.Request(
                                f"{base_url}/api/chat",
                                data=json.dumps(ping_payload).encode("utf-8"),
                                headers={"Content-Type": "application/json"},
                                method="POST",
                            )
                            with urllib.request.urlopen(ping_req, timeout=5.0) as ping_resp:
                                results["ollama"]["pinned_model"] = target_model
                                results["ollama"]["status"] = ping_resp.status == 200
            except Exception as e:
                results["ollama"]["error"] = str(e)

            return results

        if background:
            if not _PREWARM_LOCK.acquire(blocking=False):
                return {"prewarmed": False, "mode": "background", "reason": "already_running"}

            def _bg_prewarm() -> None:
                try:
                    _do_prewarm()
                finally:
                    _PREWARM_LOCK.release()

            t = threading.Thread(target=_bg_prewarm, name="scout-prewarm", daemon=True)
            t.start()
            return {"prewarmed": True, "mode": "background"}
        with _PREWARM_LOCK:
            return _do_prewarm()

    def slice(
        self,
        slices: List[str],
        *,
        root_dir: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Extract batch AST symbol/line slices, supporting both local paths and `docker://` URIs."""
        return scout_slices(slices, root_dir=root_dir)

    async def scout_many(
        self,
        target_paths: List[Union[str, Path]],
        query: str = "Analyze this file, identify any errors or anomalies, and extract key functions/logic.",
        max_bytes: int = 500_000,
        budget: str = "auto",
        max_tokens: Optional[int] = None,
    ) -> List[ScoutResult]:
        """
        Execute concurrent on-device scout runs across multiple files/directories in a single turn.
        Resilient against individual missing/corrupted file exceptions so the batch never crashes.
        # [direct-edit]
        """
        if not target_paths:
            return []
        tasks = [
            self.scout(p, query=query, max_bytes=max_bytes, budget=budget, max_tokens=max_tokens)
            for p in target_paths
        ]
        gathered = await asyncio.gather(*tasks, return_exceptions=True)
        results: List[ScoutResult] = []
        for p, res in zip(target_paths, gathered):
            if isinstance(res, Exception):
                err_msg = f"[Error] {type(res).__name__}: {res}"
                results.append(
                    ScoutResult(
                        target=str(p),
                        query=query,
                        findings=err_msg,
                        input_tokens_est=0,
                        output_tokens=estimate_tokens(err_msg),
                        tokens_saved=0,
                        savings_pct=0.0,
                        duration_seconds=0.0,
                        model_name=getattr(self.engine, "model_name", "local_scout"),
                        is_local=False,
                        read_latency_ms=0.0,
                        error=err_msg,
                    )
                )
            else:
                results.append(res)
        return results


def prewarm_scout(
    background: bool = True,
    *,
    warm_ollama: Optional[bool] = None,
) -> Dict[str, Any]:
    """Module-level helper to trigger non-blocking scout prewarm. # [direct-edit]"""
    scout = ReconScout()
    return scout.prewarm(background=background, warm_ollama=warm_ollama)


def speculative_prescout(target_path: Union[str, Path], query: Optional[str] = None) -> bool:
    """
    Speculatively pre-digest a file in the background upon ast_slice_gate denial.
    Populates scout_digest_cache under both the query key and the file default key SHA-256(raw_content + "::default").
    # [direct-edit]
    """
    try:
        resolved = Path(os.path.expanduser(str(target_path))).resolve()
        if not resolved.is_file():
            return False

        # If thermally throttled, do not launch speculative LLM work
        try:
            from whole_body_compute.local.supervisor import default_supervisor

            health = default_supervisor.check_health()
            if getattr(health, "should_throttle", False) or not getattr(health, "is_safe", True):
                return False
        except Exception:
            pass

        q_str = query or "Analyze this file, identify any errors or anomalies, and extract key functions/logic."

        # Fast zero-read path+mtime+size check first
        if get_fresh_file_digest(resolved, query_scope=_normalize_scout_query_scope(q_str)) is not None:
            return True
        if _normalize_scout_query_scope(q_str) != "default" and get_fresh_file_digest(resolved, query_scope="default") is not None:
            return True

        # Fallback content-hash check aligned with ReconScout._scout_impl cache keys
        try:
            from whole_body_compute.shield import get_default_shield_db_path

            db_p = get_default_shield_db_path()
            if db_p.exists() and db_p.stat().st_size > 0:
                resolved_budget, resolved_max_chars = resolve_scout_budget(
                    resolved, q_str, budget="auto", max_tokens=None
                )
                raw_text = resolved.read_bytes()[:500_000].decode("utf-8", errors="replace")
                q_key = _build_scout_cache_key(raw_text, q_str, resolved_budget, resolved_max_chars)
                def_key = _build_scout_cache_key(raw_text, "::default", resolved_budget, resolved_max_chars)
                with connect_sqlite(db_p, readonly=True, busy_timeout_ms=1000) as conn:
                    row = conn.execute(
                        "SELECT 1 FROM scout_digest_cache WHERE cache_key = ? OR cache_key = ? LIMIT 1;",
                        (def_key, q_key),
                    ).fetchone()
                    if row:
                        return True  # Already cached
        except Exception:
            pass

        # If running under pytest or subprocesses disabled, run via daemon thread
        is_test = "PYTEST_CURRENT_TEST" in os.environ or wbc_bool_env("WBC_DISABLE_SPECULATIVE_SUBPROCESS")
        if is_test:
            import threading

            def _in_thread():
                try:
                    scout_obj = ReconScout()
                    asyncio.run(scout_obj.scout(resolved, query=q_str, record_shield=False))
                except Exception:
                    pass

            th = threading.Thread(target=_in_thread, name="speculative-prescout", daemon=True)
            th.start()
            return True
        else:
            # Spawn detached background subprocess that survives CLI hook process exit
            import subprocess

            bg_env = os.environ.copy()
            bg_env["WBC_SPECULATIVE_PRESCOUT"] = "1"
            subprocess.Popen(
                [sys.executable, "-m", "whole_body_compute.local.scout", str(resolved), "-q", q_str],
                env=bg_env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            return True
    except Exception:
        return False


_LOG_LEVEL_RE = re.compile(
    r"\b(CRITICAL|FATAL|ERROR|EXCEPTION|TRACEBACK|WARN(?:ING)?|INFO|DEBUG)\b",
    re.IGNORECASE,
)
_LOG_ERROR_LINE_RE = re.compile(
    r"(?:\b(?:CRITICAL|FATAL|ERROR|EXCEPTION|Traceback|OOM|TimeoutError|ConnectionRefusedError)\b|HTTP/\d\.\d\"\s+5\d\d|\b5\d\d\s+Internal Server Error\b)",
    re.IGNORECASE,
)


def _normalize_error_signature(line: str, max_len: int = 160) -> str:
    """Normalize timestamps, hex addresses, and long numbers for error grouping."""
    sig = re.sub(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?Z?\b", "<TS>", line)
    sig = re.sub(r"0x[0-9a-fA-F]+", "<HEX>", sig)
    sig = re.sub(r"\b\d{4,}\b", "<NUM>", sig)
    sig = " ".join(sig.split())
    return sig[:max_len]


def _truncate_sample(item: Any, max_chars: int = 240) -> Any:
    if isinstance(item, str):
        return item if len(item) <= max_chars else item[:max_chars] + "..."
    try:
        rendered = json.dumps(item, ensure_ascii=False)
        if len(rendered) <= max_chars:
            return item
        return rendered[:max_chars] + "..."
    except Exception:
        s = str(item)
        return s if len(s) <= max_chars else s[:max_chars] + "..."


def _fetch_docker_target_via_exec(
    raw_uri: str,
    *,
    timeout_seconds: float = 15.0,
    max_bytes: int = 5_000_000,
) -> tuple[Optional[Path], Optional[Path], Optional[str], Optional[str], bool]:
    """Read-only `docker exec` fetcher for `docker://<container>/<abs_path>` and `docker://<container>:/<abs_path>`.

    Validates `<container>` against `^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$` and `<abs_path>` starting
    with `/` (rejecting NUL bytes, `..` traversal, and sensitive credential paths).
    Returns `(staged_path, temp_root_to_cleanup, err_code, err_msg, is_dir_listing)`.
    """
    from whole_body_compute.local.docker_scout import parse_docker_uri

    container, container_path, err_code, err_msg = parse_docker_uri(raw_uri)
    if err_code or not container or not container_path:
        return None, None, err_code, err_msg, False
    if not container_path.startswith("/") or "\x00" in container_path:
        return None, None, "invalid_path", f"Invalid container path: {container_path!r}", False

    try:
        proc = subprocess.run(
            ["docker", "exec", container, "cat", "--", container_path],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return (
            None,
            None,
            "docker_timeout",
            f"Timed out ({timeout_seconds:.0f}s) reading {container}:{container_path}.",
            False,
        )
    except FileNotFoundError:
        return None, None, "docker_not_found", "Docker CLI is not installed or not in PATH.", False
    except OSError as exc:
        return None, None, "docker_os_error", f"Docker exec error: {exc}", False

    is_dir_listing = False
    raw_text = proc.stdout or ""
    if proc.returncode != 0:
        err_text = (proc.stderr or proc.stdout or "").strip()
        looks_like_dir = (
            "is a directory" in err_text.lower()
            or container_path == "/"
            or raw_uri.strip().endswith("/")
        )
        if looks_like_dir:
            try:
                find_proc = subprocess.run(
                    [
                        "docker",
                        "exec",
                        container,
                        "find",
                        container_path,
                        "-maxdepth",
                        "3",
                        "-not",
                        "-path",
                        "*/.*",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return (
                    None,
                    None,
                    "docker_timeout",
                    f"Timed out ({timeout_seconds:.0f}s) listing {container}:{container_path}.",
                    False,
                )
            except OSError as exc:
                return None, None, "docker_os_error", f"Docker find error: {exc}", False
            if find_proc.returncode == 0:
                dir_lines = (find_proc.stdout or "").splitlines()
                capped = dir_lines[:200]
                if len(dir_lines) > 200:
                    capped.append(f"... [{len(dir_lines) - 200} more entries truncated]")
                raw_text = "\n".join(capped) + ("\n" if capped else "")
                is_dir_listing = True
            else:
                find_err = (find_proc.stderr or find_proc.stdout or err_text)[:240]
                return (
                    None,
                    None,
                    "docker_exec_failed",
                    f"Failed to read {container}:{container_path} via docker exec: {find_err}",
                    False,
                )
        else:
            return (
                None,
                None,
                "docker_exec_failed",
                f"Failed to read {container}:{container_path} via docker exec: {err_text[:240]}",
                False,
            )

    if len(raw_text.encode("utf-8", errors="replace")) > max_bytes:
        raw_text = raw_text[:max_bytes] + "\n... [truncated at 5 MB container scout limit]\n"

    try:
        from whole_body_compute.redaction import redact_secrets

        raw_text = redact_secrets(raw_text)
    except Exception:
        pass

    tmp_root = Path(tempfile.mkdtemp(prefix="wbc_docker_scout_"))
    basename = Path(container_path).name or "docker_target"
    if is_dir_listing and not basename.endswith(".txt"):
        basename = f"{basename}_dir_listing.txt"
    dest = tmp_root / basename
    try:
        fd = os.open(str(dest), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(raw_text)
    except OSError as exc:
        shutil.rmtree(tmp_root, ignore_errors=True)
        return None, None, "docker_stage_error", f"Failed staging docker content: {exc}", False

    return dest, tmp_root, None, None, is_dir_listing


def scout_slices(
    slices: List[str],
    *,
    root_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Extract batch AST/line slices, supporting local files and `docker://` container URIs."""
    from whole_body_compute.local.symbols import extract_batch_symbol_slices

    if not any(isinstance(s, str) and s.strip().startswith("docker://") for s in slices):
        return extract_batch_symbol_slices(slices, root_dir=root_dir)

    docker_tmp_roots: List[Path] = []
    docker_cache: Dict[str, tuple[Optional[Path], Optional[str]]] = {}
    rewritten_specs: List[str] = []
    spec_to_orig: Dict[str, str] = {}
    staged_to_uri: Dict[str, str] = {}
    failed_slices: Dict[str, Dict[str, Any]] = {}

    try:
        for raw_spec in slices:
            spec = str(raw_spec or "").strip()
            if not spec.startswith("docker://"):
                rewritten_specs.append(spec)
                continue
            if ":" not in spec:
                failed_slices[spec] = {
                    "status": "error",
                    "reason": f"Invalid slice spec '{spec}'. Expected 'docker://container/path:Symbol'.",
                }
                continue
            file_part, target_part = spec.rsplit(":", 1)
            if not target_part or target_part.startswith("/"):
                failed_slices[spec] = {
                    "status": "error",
                    "reason": f"Missing symbol or line range in slice spec '{spec}'.",
                }
                continue
            if file_part not in docker_cache:
                staged_p, tmp_rt, _err_c, err_m, is_dir = _fetch_docker_target_via_exec(file_part)
                if tmp_rt is not None:
                    docker_tmp_roots.append(tmp_rt)
                if err_m or staged_p is None or is_dir:
                    docker_cache[file_part] = (None, err_m or "Target is a directory, expected a file")
                else:
                    docker_cache[file_part] = (staged_p, None)
            cached_p, cached_err = docker_cache[file_part]
            if cached_p is None:
                failed_slices[spec] = {
                    "status": "error",
                    "file": file_part,
                    "symbol": target_part,
                    "reason": cached_err or "Failed to fetch container file",
                }
                continue
            staged_spec = f"{cached_p}:{target_part}"
            rewritten_specs.append(staged_spec)
            spec_to_orig[staged_spec] = spec
            staged_to_uri[str(cached_p)] = file_part
            try:
                staged_to_uri[str(cached_p.resolve())] = file_part
            except OSError:
                pass

        res = (
            extract_batch_symbol_slices(rewritten_specs, root_dir=root_dir)
            if rewritten_specs
            else {"count": 0, "total_lines": 0, "slices": {}, "formatted": ""}
        )

        # Remap temp staging paths back to original `docker://...` URIs
        raw_slices_map = res.get("slices") if isinstance(res.get("slices"), dict) else {}
        remapped_slices: Dict[str, Any] = {}
        for k, info in raw_slices_map.items():
            orig_k = spec_to_orig.get(k, k)
            if isinstance(info, dict):
                info_copy = dict(info)
                f_val = str(info_copy.get("file") or "")
                if f_val in staged_to_uri:
                    info_copy["file"] = staged_to_uri[f_val]
                remapped_slices[orig_k] = info_copy
            else:
                remapped_slices[orig_k] = info
        for fk, finfo in failed_slices.items():
            remapped_slices[fk] = finfo

        formatted = str(res.get("formatted") or "")
        for staged_str, orig_uri in sorted(staged_to_uri.items(), key=lambda kv: len(kv[0]), reverse=True):
            formatted = formatted.replace(staged_str, orig_uri)
        if failed_slices:
            err_lines = [f"[Error] {fk}: {fv.get('reason', 'error')}" for fk, fv in failed_slices.items()]
            formatted = (formatted + "\n" + "\n".join(err_lines)).strip()
        try:
            from whole_body_compute.redaction import redact_secrets

            formatted = redact_secrets(formatted)
        except Exception:
            pass

        out = dict(res)
        out["slices"] = remapped_slices
        out["formatted"] = formatted
        if failed_slices and not rewritten_specs:
            out["error"] = next(iter(failed_slices.values())).get("reason", "slice_failed")
        return out
    finally:
        for tmp_rt in docker_tmp_roots:
            shutil.rmtree(tmp_rt, ignore_errors=True)


def scout_localize(
    localize_cmd: str,
    *,
    pass_cmd: str | list[str] | None = None,
    repo_root: str | Path | None = None,
    top_k: int = 6,
    max_passing: int = 8,
    timeout_sec: float = 15.0,
    budget: str = "auto",
    max_tokens: int | None = None,
    include_tests: bool = False,
) -> dict[str, Any]:
    """Run zero-cost SBFL localization and bundle top-K AST slices within budget."""
    if os.environ.get("WBC_SBFL_ACTIVE", "").strip().lower() in ("1", "true", "yes"):
        return {
            "status": "skipped",
            "reason": "WBC_SBFL_ACTIVE=1 recursive guard",
            "report": None,
            "formatted": "⏭️ SBFL localization skipped (WBC_SBFL_ACTIVE=1 recursive guard).",
            "slices": {},
            "raw_full_tokens": 0,
            "emitted_tokens": 0,
            "tokens_saved": 0,
            "savings_pct": 0.0,
        }

    from whole_body_compute.local.sbfl import run_sbfl
    from whole_body_compute.local.symbols import (
        extract_batch_symbol_slices,
        fence_language_for_path,
    )

    resolved_root = Path(repo_root or Path.cwd()).resolve()
    prev_sbfl_active = os.environ.get("WBC_SBFL_ACTIVE")
    os.environ["WBC_SBFL_ACTIVE"] = "1"
    try:
        report = run_sbfl(
            localize_cmd,
            pass_cmd=pass_cmd,
            repo_root=resolved_root,
            top_k=top_k,
            max_passing=max_passing,
            timeout_sec=timeout_sec,
            include_tests=include_tests,
        )
    finally:
        if prev_sbfl_active is None:
            os.environ.pop("WBC_SBFL_ACTIVE", None)
        else:
            os.environ["WBC_SBFL_ACTIVE"] = prev_sbfl_active

    batch_result = (
        extract_batch_symbol_slices(report.slice_specs, root_dir=resolved_root)
        if report.slice_specs
        else {"count": 0, "total_lines": 0, "slices": {}, "formatted": ""}
    )
    slices_map = batch_result.get("slices")
    if not isinstance(slices_map, dict):
        slices_map = {}

    budget_key = (budget or "auto").strip().lower()
    budget_map = {"compact": 1200, "standard": 2500, "deep": 4500, "auto": 2500}
    token_ceiling = (
        max(1, int(max_tokens))
        if max_tokens is not None
        else budget_map.get(budget_key, 2500)
    )
    char_ceiling = token_ceiling * 4
    footer_reserve = 96

    parts: list[str] = [report.format_header()]
    if report.error_summary:
        parts.append(f"Failure: {report.error_summary}")
    parts.append("---")
    used_chars = sum(len(p) for p in parts) + max(0, len(parts) - 1)

    if not report.suspects:
        parts.append("\n(No executed user-project suspect symbols captured.)")
    else:
        emitted_suspects = report.suspects[:2] if report.confidence == "low" else report.suspects
        for idx, suspect in enumerate(emitted_suspects):
            info = slices_map.get(suspect.slice_spec)
            fpath = (resolved_root / suspect.file_path).resolve() if suspect.file_path else None
            fence_lang = fence_language_for_path(fpath) if fpath else "python"
            fence_lang = fence_lang or "python"

            if isinstance(info, dict) and info.get("status") == "ok":
                content = str(info.get("content") or "")
                s_line = int(info.get("start_line") or suspect.start_line or 1)
                e_line = int(info.get("end_line") or suspect.end_line or s_line)
                block_header = f"#### #{suspect.rank} `{suspect.symbol_id}` (L{s_line}-L{e_line})"
            elif fpath is not None and fpath.is_file() and suspect.start_line > 0:
                try:
                    file_lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
                    s_line = max(1, suspect.start_line)
                    e_line = min(len(file_lines), max(s_line, suspect.end_line), s_line + 119)
                    content = "\n".join(file_lines[s_line - 1 : e_line])
                    block_header = f"#### #{suspect.rank} `{suspect.symbol_id}` (L{s_line}-L{e_line})"
                except OSError:
                    content = ""
                    block_header = f"#### #{suspect.rank} `{suspect.symbol_id}`"
            else:
                reason = info.get("reason", "unavailable") if isinstance(info, dict) else "unavailable"
                fence_lang = "text"
                content = f"# Slice unavailable: {reason}"
                block_header = f"#### #{suspect.rank} `{suspect.symbol_id}`"

            block = f"\n{block_header}\n```{fence_lang}\n{content}\n```"
            avail = char_ceiling - used_chars - footer_reserve
            if avail >= len(block) + 1:
                parts.append(block)
                used_chars += len(block) + 1
                continue

            overhead = len(block_header) + len(fence_lang) + 42
            if avail > overhead:
                keep_chars = avail - overhead
                clipped = content[:keep_chars]
                if "\n" in clipped:
                    clipped = clipped.rsplit("\n", 1)[0]
                parts.append(
                    f"\n{block_header}\n```{fence_lang}\n{clipped}\n... [truncated for {budget_key} budget]\n```"
                )
            else:
                omitted = len(emitted_suspects) - idx
                note = f"\n... [{omitted} lower-ranked suspect slice(s) omitted for {budget_key} budget]"
                if used_chars + len(note) + footer_reserve <= char_ceiling:
                    parts.append(note)
            break

    raw_full_tokens = 0
    seen_files: set[Path] = set()
    for suspect in report.suspects:
        if not suspect.file_path:
            continue
        fpath = (resolved_root / suspect.file_path).resolve()
        if fpath in seen_files or not fpath.is_file():
            continue
        seen_files.add(fpath)
        try:
            raw_full_tokens += len(fpath.read_text(encoding="utf-8", errors="replace")) // 4
        except OSError as exc:
            logger.debug("scout_localize raw_full_tokens read failed: %s", exc)

    body_text = "\n".join(parts)
    est_emitted = max(1, len(body_text) // 4)
    est_saved = max(0, raw_full_tokens - est_emitted)
    est_pct = round((est_saved / raw_full_tokens) * 100.0, 1) if raw_full_tokens > 0 else 0.0
    footer = f"[Shield Savings: {est_emitted:,} vs {raw_full_tokens:,} full-file tokens ({est_pct:.1f}% saved)]"
    emitted_tokens = max(1, (len(body_text) + 1 + len(footer)) // 4)
    tokens_saved = max(0, raw_full_tokens - emitted_tokens)
    savings_pct = round((tokens_saved / raw_full_tokens) * 100.0, 1) if raw_full_tokens > 0 else 0.0
    footer = f"[Shield Savings: {emitted_tokens:,} vs {raw_full_tokens:,} full-file tokens ({savings_pct:.1f}% saved)]"
    formatted = f"{body_text}\n{footer}"

    dur_ms = max(1.0, float(report.elapsed_ms))
    try:
        from whole_body_compute.local.telemetry import record_hybrid_step

        record_hybrid_step(
            stage="local_scout",
            model_name="deterministic-sbfl-spectrum",
            is_local=True,
            duration_ms=int(dur_ms),
            input_tokens=raw_full_tokens,
            output_tokens=emitted_tokens,
            tokens_saved=tokens_saved,
            savings_pct=savings_pct,
            ingress_latency_ms=dur_ms,
            success=bool(report.suspects),
            target=localize_cmd[:120],
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("scout_localize telemetry skipped: %s", exc)
    if report.suspects and raw_full_tokens > 0:
        try:
            from whole_body_compute.shield import record_shield_event

            record_shield_event(
                event_type="ast_slice_gate",
                target=localize_cmd[:160],
                raw_tokens_est=raw_full_tokens,
                compressed_tokens_est=emitted_tokens,
                tokens_saved=tokens_saved,
                secrets_blocked=0,
                latency_ms=dur_ms,
                action_mode="cli_sbfl_localize",
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("scout_localize shield ledger skipped: %s", exc)

    return {
        "status": "ok",
        "report": report.to_dict(),
        "formatted": formatted,
        "slices": batch_result.get("slices", []),
        "raw_full_tokens": raw_full_tokens,
        "emitted_tokens": emitted_tokens,
        "tokens_saved": tokens_saved,
        "savings_pct": savings_pct,
    }


def scout_json_log(
    target_path: Union[str, Path],
    *,
    head_n: int = 3,
    tail_n: int = 3,
    max_errors: int = 10,
    max_bytes: int = 5_000_000,
) -> Dict[str, Any]:
    """Deterministically summarize large JSON, JSONL, or log files without invoking an LLM.

    Extracts format, record/line counts, top-level keys, log level distribution,
    top errors/anomalies, and head/tail samples so agents avoid ad-hoc `python3 -c` turns.
    """
    from collections import Counter

    if isinstance(target_path, str) and target_path.strip().startswith("docker://"):
        staged_p, tmp_rt, _err_c, err_m, _is_dir = _fetch_docker_target_via_exec(
            target_path, max_bytes=max_bytes
        )
        try:
            if staged_p is None:
                return {
                    "target": str(target_path),
                    "format": "error",
                    "size_bytes": 0,
                    "truncated": False,
                    "record_count": 0,
                    "keys": [],
                    "key_counts": {},
                    "level_counts": {},
                    "error_count": 0,
                    "top_errors": [],
                    "head_sample": [],
                    "tail_sample": [],
                    "summary": f"Error: {err_m}",
                    "error": err_m or "docker_exec_failed",
                }
            res = scout_json_log(
                staged_p,
                head_n=head_n,
                tail_n=tail_n,
                max_errors=max_errors,
                max_bytes=max_bytes,
            )
            res["target"] = str(target_path)
            return res
        finally:
            if tmp_rt is not None:
                shutil.rmtree(tmp_rt, ignore_errors=True)

    path = Path(target_path).expanduser()
    if not path.is_file():
        return {
            "target": str(path),
            "format": "missing",
            "size_bytes": 0,
            "truncated": False,
            "record_count": 0,
            "keys": [],
            "key_counts": {},
            "level_counts": {},
            "error_count": 0,
            "top_errors": [],
            "head_sample": [],
            "tail_sample": [],
            "summary": f"Error: File not found: {path}",
            "error": f"File not found: {path}",
        }

    size_bytes = path.stat().st_size
    truncated = size_bytes > max_bytes
    raw_bytes = path.read_bytes()[:max_bytes]
    text = raw_bytes.decode("utf-8", errors="replace")
    ext = path.suffix.lower()

    key_counts: Counter = Counter()
    level_counts: Counter = Counter()
    error_counts: Counter = Counter()
    head_sample: List[Any] = []
    tail_sample: List[Any] = []
    fmt = "text_log"
    record_count = 0
    parse_errors = 0

    def _record_dict_anomalies(obj: Dict[str, Any]) -> None:
        for lvl_key in ("level", "severity", "log_level", "status"):
            val = obj.get(lvl_key)
            if isinstance(val, str) and val.strip():
                lvl = val.strip().upper()
                level_counts[lvl] += 1
                if lvl in {"ERROR", "CRITICAL", "FATAL", "EXCEPTION", "FAILED", "FAIL"}:
                    msg = (
                        obj.get("error")
                        or obj.get("message")
                        or obj.get("msg")
                        or obj.get("detail")
                        or json.dumps(obj, ensure_ascii=False)
                    )
                    error_counts[_normalize_error_signature(str(msg))] += 1
                break
        else:
            if obj.get("error") or obj.get("exception") or obj.get("traceback"):
                err_val = obj.get("error") or obj.get("exception") or obj.get("traceback")
                level_counts["ERROR"] += 1
                error_counts[_normalize_error_signature(str(err_val))] += 1

    # 1. Try whole-file JSON for .json (or if stripped text starts with { or [ and isn't multi-line JSONL)
    parsed_whole: Any = None
    whole_json_ok = False
    stripped = text.lstrip()
    if ext == ".json" or (ext not in {".jsonl", ".ndjson", ".log", ".err", ".out", ".trace"} and stripped.startswith(("{", "["))):
        try:
            parsed_whole = json.loads(text)
            whole_json_ok = True
        except Exception:
            whole_json_ok = False

    if whole_json_ok:
        if isinstance(parsed_whole, dict):
            fmt = "json_object"
            record_count = len(parsed_whole)
            for k, v in parsed_whole.items():
                key_counts[str(k)] += 1
                if isinstance(v, dict):
                    _record_dict_anomalies(v)
                elif isinstance(v, list):
                    for item in v:
                        if isinstance(item, dict):
                            _record_dict_anomalies(item)
            _record_dict_anomalies(parsed_whole)
            items = list(parsed_whole.items())
            head_sample = [{k: _truncate_sample(v)} for k, v in items[:head_n]]
            tail_sample = [{k: _truncate_sample(v)} for k, v in items[-tail_n:]] if tail_n > 0 else []
        elif isinstance(parsed_whole, list):
            fmt = "json_array"
            record_count = len(parsed_whole)
            for item in parsed_whole:
                if isinstance(item, dict):
                    for k in item.keys():
                        key_counts[str(k)] += 1
                    _record_dict_anomalies(item)
                elif isinstance(item, str) and _LOG_ERROR_LINE_RE.search(item):
                    level_counts["ERROR"] += 1
                    error_counts[_normalize_error_signature(item)] += 1
            head_sample = [_truncate_sample(x) for x in parsed_whole[:head_n]]
            tail_sample = [_truncate_sample(x) for x in parsed_whole[-tail_n:]] if tail_n > 0 else []
        else:
            fmt = "json_scalar"
            record_count = 1
            head_sample = [_truncate_sample(parsed_whole)]
            tail_sample = head_sample
    else:
        lines = [ln for ln in text.splitlines() if ln.strip()]
        record_count = len(lines)
        # Check if JSONL
        is_jsonl = ext in {".jsonl", ".ndjson"}
        if not is_jsonl and lines:
            sample_check = lines[: min(5, len(lines))]
            json_hits = 0
            for sl in sample_check:
                if sl.lstrip().startswith("{"):
                    try:
                        json.loads(sl)
                        json_hits += 1
                    except Exception:
                        pass
            if json_hits >= max(1, len(sample_check) // 2):
                is_jsonl = True

        if is_jsonl:
            fmt = "jsonl"
            parsed_records: List[Any] = []
            for ln in lines:
                try:
                    rec = json.loads(ln)
                    parsed_records.append(rec)
                    if isinstance(rec, dict):
                        for k in rec.keys():
                            key_counts[str(k)] += 1
                        _record_dict_anomalies(rec)
                except Exception:
                    parse_errors += 1
                    error_counts[_normalize_error_signature(f"JSONDecodeError: {ln}")] += 1
            head_sample = [_truncate_sample(r) for r in parsed_records[:head_n]]
            tail_sample = [_truncate_sample(r) for r in parsed_records[-tail_n:]] if tail_n > 0 else []
        else:
            fmt = "text_log"
            for ln in lines:
                m = _LOG_LEVEL_RE.search(ln)
                if m:
                    lvl = m.group(1).upper()
                    if lvl == "WARN":
                        lvl = "WARNING"
                    level_counts[lvl] += 1
                if _LOG_ERROR_LINE_RE.search(ln):
                    error_counts[_normalize_error_signature(ln)] += 1
            head_sample = [_truncate_sample(ln) for ln in lines[:head_n]]
            tail_sample = [_truncate_sample(ln) for ln in lines[-tail_n:]] if tail_n > 0 else []

    top_errors = [
        {"message": msg, "count": cnt}
        for msg, cnt in error_counts.most_common(max_errors)
    ]
    top_keys = [k for k, _ in key_counts.most_common(50)]
    total_errors = sum(error_counts.values())

    summary_lines = [
        f"File: {path.name} ({fmt}, {size_bytes} bytes, {record_count} records/lines"
        + (", truncated" if truncated else "")
        + ")",
    ]
    if top_keys:
        summary_lines.append(f"Keys ({len(top_keys)}): {', '.join(top_keys[:15])}")
    if level_counts:
        lvl_str = ", ".join(f"{k}={v}" for k, v in level_counts.most_common(8))
        summary_lines.append(f"Levels: {lvl_str}")
    if parse_errors:
        summary_lines.append(f"JSON parse errors: {parse_errors}")
    if top_errors:
        summary_lines.append(f"Top errors/anomalies ({total_errors} total):")
        for err in top_errors[:5]:
            summary_lines.append(f"  - [{err['count']}x] {err['message']}")
    else:
        summary_lines.append("Errors/anomalies: 0")

    return {
        "target": str(path),
        "format": fmt,
        "size_bytes": size_bytes,
        "truncated": truncated,
        "record_count": record_count,
        "parse_errors": parse_errors,
        "keys": top_keys,
        "key_counts": dict(key_counts.most_common(50)),
        "level_counts": dict(level_counts),
        "error_count": total_errors,
        "top_errors": top_errors,
        "head_sample": head_sample,
        "tail_sample": tail_sample,
        "summary": "\n".join(summary_lines),
    }


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint for VoiceFi On-Device Recon Scout."""
    import argparse
    import asyncio

    parser = argparse.ArgumentParser(description="VoiceFi On-Device Recon Scout")
    parser.add_argument("target", nargs="*", default=[], help="Target file(s) or directory(ies) to pre-digest")
    parser.add_argument(
        "--slice",
        "--slices",
        dest="slices",
        nargs="+",
        default=[],
        help="Multi-file batch AST symbol slices (e.g. file.py:SymbolName file.py:10-50)",
    )
    parser.add_argument(
        "--localize",
        dest="localize_cmd",
        default=None,
        help="Failing test or reproducer command for zero-cost SBFL localization",
    )
    parser.add_argument(
        "--pass-cmd",
        dest="pass_cmds",
        action="append",
        default=[],
        help="Optional passing baseline command for SBFL spectrum contrast (repeatable)",
    )
    parser.add_argument(
        "--top",
        dest="top_k",
        type=int,
        default=6,
        help="Maximum ranked SBFL suspect slices to emit (default: 6)",
    )
    parser.add_argument(
        "--repo-root",
        dest="repo_root",
        default=None,
        help="Repository root directory for SBFL localization (default: cwd)",
    )
    parser.add_argument(
        "--query",
        "-q",
        type=str,
        default="Analyze this file, identify any errors or anomalies, and extract key functions/logic.",
        help="Recon objective",
    )
    parser.add_argument(
        "--model",
        "-m",
        type=str,
        default=None,
        help="Optional local model override",
    )
    parser.add_argument(
        "--budget",
        choices=["auto", "compact", "standard", "deep"],
        default="auto",
        help="Output digest budget mode (auto, compact ~800 tok, standard ~2k tok, deep ~4k tok)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Explicit maximum output token budget override (~4 chars/token)",
    )
    parser.add_argument("--json", action="store_true", help="Output results as JSON")
    parser.add_argument(
        "--json-log",
        action="store_true",
        help="Deterministic structured JSON/JSONL/log digest (keys, counts, top errors, head/tail) without invoking LLM",
    )
    args = parser.parse_args(argv)

    if args.localize_cmd:
        pass_arg: str | list[str] | None = None
        if args.pass_cmds:
            pass_arg = args.pass_cmds[0] if len(args.pass_cmds) == 1 else list(args.pass_cmds)
        res = scout_localize(
            args.localize_cmd,
            pass_cmd=pass_arg,
            repo_root=args.repo_root,
            top_k=args.top_k,
            budget=args.budget,
            max_tokens=args.max_tokens,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(res.get("formatted", ""))
        return 0

    if args.slices:
        t0_slice = time.perf_counter()
        res = scout_slices(args.slices)
        slice_dur_ms = max(1, int((time.perf_counter() - t0_slice) * 1000))
        raw_tok = int(res.get("raw_tokens_est") or 0)
        out_tok = int(res.get("output_tokens_est") or max(1, len(res.get("formatted", "")) // 4))
        slices_map = res.get("slices")
        all_failed = (
            isinstance(slices_map, dict)
            and len(slices_map) > 0
            and not any(isinstance(v, dict) and v.get("status") == "ok" for v in slices_map.values())
        )
        if raw_tok <= 0 and isinstance(slices_map, dict):
            seen_files: set[str] = set()
            raw_bytes = 0
            for sl_info in slices_map.values():
                if not isinstance(sl_info, dict) or sl_info.get("status") != "ok":
                    continue
                sl_file = sl_info.get("file")
                if not sl_file:
                    continue
                try:
                    p = Path(sl_file)
                    if p.is_file():
                        resolved = str(p.resolve())
                        if resolved not in seen_files:
                            seen_files.add(resolved)
                            raw_bytes += p.stat().st_size
                except Exception:
                    pass
            if raw_bytes > 0:
                raw_tok = max(out_tok, raw_bytes // 4)
        saved_tok = int(res.get("tokens_saved") or max(0, raw_tok - out_tok))
        if raw_tok <= 0 and out_tok > 0:
            raw_tok = out_tok + saved_tok
        sav_pct = round((saved_tok / raw_tok) * 100.0, 1) if raw_tok > 0 else 0.0
        slice_target = ",".join(
            f"{Path(str(s).rsplit(':', 1)[0]).name}:{str(s).rsplit(':', 1)[1]}" if ":" in str(s) else Path(str(s)).name
            for s in args.slices
        )[:120]
        shield_target = str(args.slices[0]) if len(args.slices) == 1 else slice_target
        try:
            from whole_body_compute.local.telemetry import record_hybrid_step

            record_hybrid_step(
                stage="local_scout",
                model_name="deterministic-ast-slice [sub-5ms]",
                is_local=True,
                duration_ms=slice_dur_ms,
                input_tokens=raw_tok,
                output_tokens=out_tok,
                tokens_saved=saved_tok,
                savings_pct=sav_pct,
                ingress_latency_ms=float(slice_dur_ms),
                success=not bool(res.get("error")) and not all_failed,
                target=slice_target,
            )
        except Exception:
            pass
        if not res.get("error") and not all_failed:
            try:
                from whole_body_compute.shield import record_shield_event

                record_shield_event(
                    event_type="ast_slice_gate",
                    target=shield_target,
                    raw_tokens_est=raw_tok,
                    compressed_tokens_est=out_tok,
                    tokens_saved=saved_tok,
                    secrets_blocked=0,
                    latency_ms=float(slice_dur_ms),
                    action_mode="cli_batch_slice",
                )
            except Exception:
                pass
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(res.get("formatted", ""))
        return 0

    if not args.target:
        parser.print_help()
        return 1

    if args.json_log:
        if len(args.target) == 1:
            digest = scout_json_log(args.target[0])
            if args.json:
                print(json.dumps(digest, indent=2))
            else:
                print(digest["summary"])
            return 1 if digest.get("error") else 0
        digests = [scout_json_log(t) for t in args.target]
        if args.json:
            print(json.dumps(digests, indent=2))
        else:
            for d in digests:
                print(d["summary"])
                print()
        return 1 if any(d.get("error") for d in digests) else 0

    engine = LocalModelEngine(model_name=args.model) if args.model else None
    scout = ReconScout(engine=engine)

    def _run(coro):
        # [direct-edit] Run safely even if an event loop is already active in current thread
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop and loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(asyncio.run, coro).result()
        return asyncio.run(coro)

    if len(args.target) == 1:
        res = _run(
            scout.scout(
                args.target[0],
                query=args.query,
                budget=args.budget,
                max_tokens=args.max_tokens,
            )
        )
        if args.json:
            print(json.dumps(res.to_dict(), indent=2))
        else:
            print(f"=== VoiceFi Recon Scout [{res.model_name}] ===")
            print(f"Target:       {res.target} (~{res.input_tokens_est} tokens)")
            print(f"Duration:     {res.duration_seconds}s (Read RAM Latency: {res.read_latency_ms}ms)")
            print(f"Tokens Saved: {res.tokens_saved} tokens ({res.savings_pct}% context compression)")
            print(f"Local Compute: {res.is_local} (Ingress: {res.ingress_mode} | Budget: {res.budget})")
            if res.error and res.error not in (res.findings or ""):
                print(f"Error:        {res.error}")
            print("\n--- Scout Findings ---")
            print(res.findings)
        return 1 if res.error else 0
    else:
        results = _run(
            scout.scout_many(
                args.target,
                query=args.query,
                budget=args.budget,
                max_tokens=args.max_tokens,
            )
        )
        if args.json:
            print(json.dumps([r.to_dict() for r in results], indent=2))
        else:
            print(f"=== VoiceFi Batch Recon Scout ({len(results)} targets) ===")
            for r in results:
                print(f"\nTarget:       {r.target} [{r.model_name}] ({r.duration_seconds}s)")
                print(f"Tokens Saved: {r.tokens_saved} tokens ({r.savings_pct}% context compression) | Ingress: {r.ingress_mode}")
                if r.error and r.error not in (r.findings or ""):
                    print(f"Error:        {r.error}")
                print("--- Findings ---")
                print(r.findings)
        return 1 if any(r.error for r in results) else 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
