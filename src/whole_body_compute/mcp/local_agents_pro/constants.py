"""Constants, tool schemas, and pure-stdlib helpers for Local Agents MCP server."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

SERVER_NAME = "whole-body-compute-local-agents"
RESOURCE_URI = "ui://wbc/local-agents.html"
RESOURCE_MIME_TYPE = "text/html;profile=mcp-app"

RESOURCE_META: dict[str, Any] = {
    "ui": {
        "prefersBorder": False,
        "csp": {
            "connectDomains": [],
            "resourceDomains": [],
            "frameDomains": [],
            "baseUriDomains": [],
        },
    }
}

MAX_OPEN_PAYLOAD_BYTES = 60 * 1024  # strictly < 64 KB
MAX_SCOUT_PAYLOAD_BYTES = 60 * 1024  # strictly < 64 KB
MAX_INLINE_SLICE_CHARS = 10_000
MAX_INLINE_SLICE_LINES = 220
MAX_APP_PAYLOAD_BYTES = 120 * 1024  # strictly < 128 KB
HTTP_PROBE_TIMEOUT_S = 0.35
SCOUT_VALID_BUDGETS = ("auto", "compact", "standard", "deep")
DEFAULT_SCOUT_QUERY = "Summarize key structure and findings"

_BLOCKED_SYSTEM_PREFIXES: tuple[Path, ...] = (
    Path("/etc"),
    Path("/private/etc"),
    Path("/System"),
    Path("/var/db"),
)

_SENSITIVE_CREDENTIAL_FILENAMES: frozenset[str] = frozenset(
    {
        "license.json",
        "posthog_personal_key",
        "authorized_keys",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "id_dsa",
        "credentials",
        "credentials.json",
    }
)
_ALLOWED_ENV_TEMPLATE_NAMES: frozenset[str] = frozenset(
    {".env.example", ".env.sample", ".env.template"}
)
_SENSITIVE_CREDENTIAL_SUFFIXES: tuple[str, ...] = (
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".token",
)

_SBFL_SHELL_METACHARS: tuple[str, ...] = ("|", "&", ";", ">", "<", "`", "$(", "${")
_SBFL_DISALLOWED_UV_FLAGS: frozenset[str] = frozenset(
    {
        "--with",
        "--with-editable",
        "--with-requirements",
        "--python",
        "--directory",
        "--project",
        "-p",
        "-w",
    }
)
_SBFL_DANGEROUS_PYTEST_FLAGS: frozenset[str] = frozenset(
    {
        "-c",
        "--config-file",
        "-o",
        "--override-ini",
        "-p",
        "--rootdir",
        "--confcutdir",
        "--basetemp",
    }
)
_SBFL_SAFE_PYTEST_VALUE_FLAGS: frozenset[str] = frozenset(
    {"-k", "-m", "--maxfail", "--tb", "--durations", "-W"}
)
_SBFL_INLINE_INTERP_FLAGS: frozenset[str] = frozenset(
    {"-c", "--command", "-e", "--eval"}
)

DEFAULT_UI_HTML_PATH = Path(__file__).parent.parent / "ui" / "local_agents.html"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "open_local_agents",
        "description": "Open the Local Agents pane and return a compact status summary.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "description": "Maximum recent runs to summarize (1-100).",
                    "minimum": 1,
                    "maximum": 100,
                },
                "task_type": {
                    "type": "string",
                    "description": "Optional task_type filter.",
                },
            },
            "required": [],
        },
        "_meta": {
            "ui": {"resourceUri": RESOURCE_URI},
            "com.google.antigravity/ui": {
                "entrypoints": [
                    {"type": "aux_pane", "title": "Local Agents"},
                    {"type": "global", "title": "Local Agents"},
                ]
            },
        },
    },
    {
        "name": "local_scout",
        "description": (
            "Warm <30ms in-process local code/log scout, batch AST symbol slicer, and $0.00 SBFL fault localizer. "
            "Prefer `slices` (e.g. ['file.py:Symbol', 'file.py:10-50']) for exact line-numbered code in one batched call "
            "(avoids prose-summary follow-up reads). Use `localize_cmd` (+ optional `pass_cmd`) for SBFL localization "
            "on pytest or workspace scripts. Reserve `target` + `query` for unfamiliar directories or large logs. "
            "Do not mix `target` and `slices` in the same call. Stop scouting once a traceback or first slice locates "
            "the exact file:line — cap at 1-2 calls per file and edit directly instead of looping on semantic queries."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Workspace file or directory path to scout (optional when `slices` is provided).",
                },
                "query": {
                    "type": "string",
                    "description": "Question or objective for scouting.",
                    "default": DEFAULT_SCOUT_QUERY,
                },
                "slices": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Multi-file batch AST symbol or line-range slices (e.g. ['file.py:Symbol', 'file.py:10-50']).",
                    "default": [],
                },
                "budget": {
                    "type": "string",
                    "enum": list(SCOUT_VALID_BUDGETS),
                    "description": "Output digest budget mode (auto, compact, standard, deep).",
                    "default": "auto",
                },
                "max_tokens": {
                    "type": "integer",
                    "description": "Optional explicit maximum output token budget override (~4 chars/token).",
                    "minimum": 100,
                    "maximum": 16000,
                },
                "localize_cmd": {
                    "type": "string",
                    "description": (
                        "Failing pytest target, python script, or workspace shell command to run "
                        "Spectrum-Based Fault Localization (SBFL) on ($0.00)."
                    ),
                },
                "pass_cmd": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                    "description": "Optional passing baseline command(s) for non-pytest SBFL localization.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Maximum ranked suspicious symbols to slice for localize_cmd (default: 6).",
                },
            },
            "required": [],
        },
        "annotations": {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
    },
    {
        "name": "app_list_local_runs",
        "description": "List merged local agent runs and shadow promotion stats (app-only).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                "status": {"type": "string"},
                "task_type": {"type": "string"},
                "mode": {"type": "string"},
            },
            "required": [],
        },
        "_meta": {"ui": {"visibility": ["app"]}},
    },
    {
        "name": "app_get_daemon_vitals",
        "description": "Probe local MLX/router daemons, LiteRT cache, and ThermalSupervisor vitals (app-only).",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
        "_meta": {"ui": {"visibility": ["app"]}},
    },
    {
        "name": "app_get_run_detail",
        "description": "Inspect sanitized detail for a single local run_id (app-only).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_id": {"type": "string", "description": "Target local run ID."},
            },
            "required": ["run_id"],
        },
        "_meta": {"ui": {"visibility": ["app"]}},
    },
]


def _run_async(coro: Any) -> Any:
    """Execute a coroutine synchronously whether or not an event loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _default_http_probe(url: str, timeout_s: float = HTTP_PROBE_TIMEOUT_S) -> dict[str, Any]:
    """Perform a fast, non-blocking HTTP GET health probe with strict short timeout."""
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=min(float(timeout_s), 0.4)) as resp:
            status_code = int(getattr(resp, "status", 200) or 200)
            raw_body = resp.read(2048).decode("utf-8", errors="replace")
            parsed: dict[str, Any] | None = None
            try:
                candidate = json.loads(raw_body)
                if isinstance(candidate, dict):
                    parsed = candidate
            except json.JSONDecodeError:
                parsed = None
            return {
                "reachable": 200 <= status_code < 400,
                "status_code": status_code,
                "payload": parsed,
            }
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return {
            "reachable": False,
            "status_code": None,
            "error": str(exc)[:160],
        }


def _json_byte_size(obj: Any) -> int:
    return len(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _extract_initialize_roots(params: dict[str, Any]) -> list[Path]:
    """Extract valid existing directory roots from MCP/LSP `initialize` params."""
    if not isinstance(params, dict):
        return []

    raw_candidates: list[str] = []

    def _add_raw(val: Any) -> None:
        if isinstance(val, str) and val.strip():
            raw_candidates.append(val.strip())

    _add_raw(params.get("rootUri"))
    _add_raw(params.get("rootPath"))

    for key in ("workspaceFolders", "roots"):
        items = params.get(key)
        if isinstance(items, (list, tuple)):
            for item in items:
                if isinstance(item, dict):
                    _add_raw(item.get("uri") or item.get("path"))
                elif isinstance(item, str):
                    _add_raw(item)

    roots: list[Path] = []
    seen: set[Path] = set()
    for raw in raw_candidates:
        if raw.startswith("file://"):
            parsed = urllib.parse.urlparse(raw)
            path_str = urllib.parse.unquote(parsed.path)
            if not path_str:
                continue
        elif "://" in raw:
            continue
        else:
            path_str = raw
        try:
            resolved = Path(os.path.expanduser(path_str)).resolve()
            if resolved.is_dir() and resolved != Path("/") and resolved not in seen:
                seen.add(resolved)
                roots.append(resolved)
        except (OSError, RuntimeError, ValueError):
            continue
    return roots
