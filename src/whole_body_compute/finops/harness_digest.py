"""Unified HarnessDigest Collector & Tier 1 Zero-PII Telemetry Schema.

Provides:
- `classify_file_hog(path, size_bytes)` to map local file reads into anonymous
  `(file_class, size_bucket)` enums without ever exposing file paths or names.
- `HarnessDigest` dataclass aggregating 24h operational vitals across harnesses
  (`hermes`, `claude_code`, `antigravity`, `cursor`, `codex`, `openclaw`).
- `HarnessDigest.to_posthog_properties()` enforcing a strict allowlist of
  numeric & enum fields plus regex-sanitized tool names (zero PII, zero paths).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

ALLOWED_HARNESSES: frozenset[str] = frozenset(
    {
        "hermes",
        "claude_code",
        "antigravity",
        "cursor",
        "codex",
        "openclaw",
        "grok_bot",
        "grok_build",
        "unknown",
    }
)

ALLOWED_FILE_CLASSES: frozenset[str] = frozenset(
    {
        "claude_md",
        "agents_md",
        "markdown_doc",
        "source_code",
        "log_file",
        "json_data",
        "other",
        "none",
    }
)

ALLOWED_SIZE_BUCKETS: frozenset[str] = frozenset(
    {
        "<20KB",
        "20-100KB",
        "100-500KB",
        ">500KB",
        "none",
    }
)

SIZE_BUCKET_ORDER: dict[str, int] = {
    "none": 0,
    "<20KB": 1,
    "20-100KB": 2,
    "100-500KB": 3,
    ">500KB": 4,
}

# Strict allowlist for sanitized tool names: alphanumeric + `_.:-`, 1..40 chars,
# no path separators (`/` or `\`), no whitespace, no `@`.
_SAFE_TOOL_NAME_RE = re.compile(r"^[a-zA-Z0-9_.:-]{1,40}$")
_SECRET_PREFIXES: tuple[str, ...] = (
    "sk-",
    "phc_",
    "ghp_",
    "gho_",
    "gsk_",
    "aiza",
    "hf_",
    "xoxb-",
    "xoxp-",
    "akia",
)

_SOURCE_CODE_EXTS: frozenset[str] = frozenset(
    {
        ".py",
        ".pyi",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".mjs",
        ".cjs",
        ".rs",
        ".go",
        ".c",
        ".cc",
        ".cpp",
        ".cxx",
        ".h",
        ".hh",
        ".hpp",
        ".swift",
        ".m",
        ".mm",
        ".java",
        ".kt",
        ".kts",
        ".scala",
        ".rb",
        ".php",
        ".cs",
        ".sh",
        ".bash",
        ".zsh",
        ".fish",
        ".sql",
        ".css",
        ".scss",
        ".html",
        ".htm",
        ".vue",
        ".svelte",
        ".lua",
        ".r",
        ".zig",
    }
)

_MARKDOWN_EXTS: frozenset[str] = frozenset({".md", ".markdown", ".mdx", ".rst"})
_LOG_EXTS: frozenset[str] = frozenset({".log", ".err", ".out"})
_JSON_EXTS: frozenset[str] = frozenset({".json", ".jsonl", ".ndjson"})

_KB_20 = 20 * 1024
_KB_100 = 100 * 1024
_KB_500 = 500 * 1024

POSTHOG_ALLOWLIST_KEYS: frozenset[str] = frozenset(
    {
        "harness",
        "profile_count",
        "sessions_24h",
        "subagent_sessions_24h",
        "subagent_incomplete_rate",
        "cache_read_tokens_24h",
        "fresh_input_tokens_24h",
        "output_tokens_24h",
        "cache_read_ratio",
        "cache_read_per_turn",
        "api_equiv_usd_24h",
        "local_call_pct",
        "local_token_pct",
        "local_fallback_rate",
        "local_api_calls_24h",
        "cloud_api_calls_24h",
        "local_tokens_24h",
        "cloud_tokens_24h",
        "estimated_local_usd_avoided_24h",
        "local_first_profile_count",
        "monster_doc_reads_24h",
        "max_single_file_rereads_24h",
        "largest_doc_bucket",
        "top_hog_class",
        "top_tools",
        "shield_interventions_24h",
        "tokens_saved_24h",
        "secrets_scrubbed_24h",
        "max_thread_turns_24h",
        "flushes_24h",
    }
)


def classify_file_hog(path: str, size_bytes: int) -> tuple[str, str]:
    """Map a local file path and byte size to anonymous `(file_class, size_bucket)`.

    Never returns any part of `path` or filename.
    """
    raw_path = str(path or "").replace("\\", "/").strip()
    basename = raw_path.rsplit("/", 1)[-1].lower() if raw_path else ""

    if basename == "claude.md":
        file_class = "claude_md"
    elif basename == "agents.md":
        file_class = "agents_md"
    else:
        dot_idx = basename.rfind(".")
        ext = basename[dot_idx:] if dot_idx > 0 else ""
        if ext in _MARKDOWN_EXTS:
            file_class = "markdown_doc"
        elif ext in _LOG_EXTS or ".log." in basename:
            file_class = "log_file"
        elif ext in _JSON_EXTS:
            file_class = "json_data"
        elif ext in _SOURCE_CODE_EXTS:
            file_class = "source_code"
        else:
            file_class = "other"

    try:
        sz = max(0, int(size_bytes))
    except (TypeError, ValueError):
        sz = 0

    if sz < _KB_20:
        size_bucket = "<20KB"
    elif sz < _KB_100:
        size_bucket = "20-100KB"
    elif sz <= _KB_500:
        size_bucket = "100-500KB"
    else:
        size_bucket = ">500KB"

    return file_class, size_bucket


def sanitize_tool_name(raw_name: Any) -> str | None:
    """Validate a tool name against the strict zero-PII regex allowlist."""
    if isinstance(raw_name, dict):
        raw_name = raw_name.get("tool") or raw_name.get("name") or ""
    if not isinstance(raw_name, str):
        return None
    name = raw_name.strip()
    if not name or "/" in name or "\\" in name or "@" in name:
        return None
    if not _SAFE_TOOL_NAME_RE.match(name):
        return None
    low = name.lower()
    if low.startswith(_SECRET_PREFIXES):
        return None
    return name


def sanitize_tool_names(raw_tools: Any, *, limit: int = 10) -> list[str]:
    """Return up to `limit` unique, allowlist-validated tool names."""
    if not isinstance(raw_tools, (list, tuple)):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_tools:
        clean = sanitize_tool_name(item)
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
            if len(out) >= limit:
                break
    return out


def _safe_int(value: Any, *, minimum: int = 0) -> int:
    try:
        if isinstance(value, bool):
            return minimum
        num = int(value)
    except (TypeError, ValueError):
        return minimum
    return max(minimum, num)


def _safe_float(
    value: Any,
    *,
    minimum: float = 0.0,
    maximum: float | None = None,
    digits: int = 4,
) -> float:
    try:
        if isinstance(value, bool):
            return minimum
        num = float(value)
    except (TypeError, ValueError):
        return minimum
    if not math.isfinite(num):
        return minimum
    num = max(minimum, num)
    if maximum is not None:
        num = min(maximum, num)
    return round(num, digits)


def max_size_bucket(buckets: list[str] | tuple[str, ...]) -> str:
    """Return the largest valid size bucket from a sequence, or `'none'`."""
    best = "none"
    best_rank = 0
    for b in buckets:
        rank = SIZE_BUCKET_ORDER.get(str(b), 0)
        if rank > best_rank:
            best_rank = rank
            best = str(b)
    return best


@dataclass
class HarnessDigest:
    """Unified 24h operational digest across agent harnesses (Tier 1 zero-PII)."""

    harness: str = "unknown"
    profile_count: int = 1
    sessions_24h: int = 0
    subagent_sessions_24h: int = 0
    subagent_incomplete_rate: float = 0.0

    cache_read_tokens_24h: int = 0
    fresh_input_tokens_24h: int = 0
    output_tokens_24h: int = 0
    cache_read_ratio: float = 0.0
    cache_read_per_turn: float = 0.0
    api_equiv_usd_24h: float = 0.0

    local_call_pct: float = 0.0
    local_token_pct: float = 0.0
    local_fallback_rate: float = 0.0
    local_api_calls_24h: int = 0
    cloud_api_calls_24h: int = 0
    local_tokens_24h: int = 0
    cloud_tokens_24h: int = 0
    estimated_local_usd_avoided_24h: float = 0.0
    local_first_profile_count: int = 0

    monster_doc_reads_24h: int = 0
    max_single_file_rereads_24h: int = 0
    largest_doc_bucket: str = "none"
    top_hog_class: str = "none"

    top_tools: list[str] = field(default_factory=list)
    shield_interventions_24h: int = 0
    tokens_saved_24h: int = 0
    secrets_scrubbed_24h: int = 0
    max_thread_turns_24h: int = 0
    flushes_24h: int = 0

    # Local-only diagnostics (strictly excluded from to_posthog_properties()).
    local_context_hogs: list[dict[str, Any]] = field(default_factory=list, repr=False)

    def to_posthog_properties(self) -> dict[str, Any]:
        """Return ONLY allowlisted zero-PII numeric/enum properties for PostHog Tier 1."""
        raw_harness = str(self.harness or "").strip().lower()
        safe_harness = raw_harness if raw_harness in ALLOWED_HARNESSES else "unknown"

        raw_bucket = str(self.largest_doc_bucket or "").strip()
        safe_bucket = raw_bucket if raw_bucket in ALLOWED_SIZE_BUCKETS else "none"

        raw_hog_class = str(self.top_hog_class or "").strip().lower()
        safe_hog_class = raw_hog_class if raw_hog_class in ALLOWED_FILE_CLASSES else "none"

        props: dict[str, Any] = {
            "harness": safe_harness,
            "profile_count": _safe_int(self.profile_count, minimum=0),
            "sessions_24h": _safe_int(self.sessions_24h, minimum=0),
            "subagent_sessions_24h": _safe_int(self.subagent_sessions_24h, minimum=0),
            "subagent_incomplete_rate": _safe_float(
                self.subagent_incomplete_rate, minimum=0.0, maximum=1.0, digits=4
            ),
            "cache_read_tokens_24h": _safe_int(self.cache_read_tokens_24h, minimum=0),
            "fresh_input_tokens_24h": _safe_int(self.fresh_input_tokens_24h, minimum=0),
            "output_tokens_24h": _safe_int(self.output_tokens_24h, minimum=0),
            "cache_read_ratio": _safe_float(
                self.cache_read_ratio, minimum=0.0, maximum=1.0, digits=4
            ),
            "cache_read_per_turn": _safe_float(self.cache_read_per_turn, minimum=0.0, digits=1),
            "api_equiv_usd_24h": _safe_float(self.api_equiv_usd_24h, minimum=0.0, digits=4),
            "local_call_pct": _safe_float(
                self.local_call_pct, minimum=0.0, maximum=100.0, digits=1
            ),
            "local_token_pct": _safe_float(
                self.local_token_pct, minimum=0.0, maximum=100.0, digits=1
            ),
            "local_fallback_rate": _safe_float(
                self.local_fallback_rate, minimum=0.0, maximum=1.0, digits=4
            ),
            "local_api_calls_24h": _safe_int(self.local_api_calls_24h, minimum=0),
            "cloud_api_calls_24h": _safe_int(self.cloud_api_calls_24h, minimum=0),
            "local_tokens_24h": _safe_int(self.local_tokens_24h, minimum=0),
            "cloud_tokens_24h": _safe_int(self.cloud_tokens_24h, minimum=0),
            "estimated_local_usd_avoided_24h": _safe_float(
                self.estimated_local_usd_avoided_24h, minimum=0.0, digits=4
            ),
            "local_first_profile_count": _safe_int(self.local_first_profile_count, minimum=0),
            "monster_doc_reads_24h": _safe_int(self.monster_doc_reads_24h, minimum=0),
            "max_single_file_rereads_24h": _safe_int(
                self.max_single_file_rereads_24h, minimum=0
            ),
            "largest_doc_bucket": safe_bucket,
            "top_hog_class": safe_hog_class,
            "top_tools": sanitize_tool_names(self.top_tools, limit=10),
            "shield_interventions_24h": _safe_int(self.shield_interventions_24h, minimum=0),
            "tokens_saved_24h": _safe_int(self.tokens_saved_24h, minimum=0),
            "secrets_scrubbed_24h": _safe_int(self.secrets_scrubbed_24h, minimum=0),
            "max_thread_turns_24h": _safe_int(self.max_thread_turns_24h, minimum=0),
            "flushes_24h": _safe_int(self.flushes_24h, minimum=0),
        }
        return props
