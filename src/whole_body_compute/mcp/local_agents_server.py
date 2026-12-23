"""
Pure-stdlib JSON-RPC 2.0 stdio MCP App server for Local Agents (`ui://wbc/local-agents.html`).

Implements SEP-1865 `ui://` resource serving and read-only visibility-split tools:
- `open_local_agents` (model + app): lightweight summary + Antigravity aux_pane/global entrypoints
- `local_scout` (model-visible, read-only): warm <30ms in-process AST/log scout & batch symbol slicer
- `app_list_local_runs` (`["app"]` only): merged, sanitized runs & promotion stats
- `app_get_daemon_vitals` (`["app"]` only): non-blocking local Metal/LiteRT/Thermal vitals
- `app_get_run_detail` (`["app"]` only): bounded, sanitized single-run inspection
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import datetime
import json
import logging
import os
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TextIO

from whole_body_compute import __version__
from whole_body_compute.core.env import wbc_path_env, wbc_str_env
from whole_body_compute.local.engine import resolve_litert_cache_dir
from whole_body_compute.local.run_events import (
    _sanitize_text,
    _sanitize_value,
    get_local_run_detail,
    list_merged_local_runs,
)
from whole_body_compute.local.shadow_ledger import is_external_models_drive_mounted
from whole_body_compute.local.supervisor import ThermalSupervisor

SERVER_NAME = "whole-body-compute-local-agents"
RESOURCE_URI = "ui://wbc/local-agents.html"
RESOURCE_MIME_TYPE = "text/html;profile=mcp-app"


_GROK_BUILD_SID_CACHE: dict[str, tuple[float, str | None]] = {}
_GROK_BUILD_SID_CACHE_TTL_S = 5.0


def _resolve_latest_grok_build_session_id(
    home_dir: Path | None = None,
    max_age_s: float = 1800.0,
) -> str | None:
    """Return the most recently active Grok Build session UUID within `max_age_s` (5s cache)."""
    env_sdir = os.environ.get("WBC_GROK_BUILD_SESSIONS_DIR", "").strip()
    if home_dir is not None:
        sessions_dir = Path(home_dir).expanduser() / ".grok" / "agent-host-daemon" / "sessions"
    elif env_sdir:
        sessions_dir = Path(env_sdir).expanduser()
    else:
        sessions_dir = Path.home() / ".grok" / "agent-host-daemon" / "sessions"

    cache_key = f"{sessions_dir}:{max_age_s}"
    now_mono = time.monotonic()
    cached = _GROK_BUILD_SID_CACHE.get(cache_key)
    if cached is not None and (now_mono - cached[0]) < _GROK_BUILD_SID_CACHE_TTL_S:
        return cached[1]

    best_mtime = -1.0
    best_sid: str | None = None
    if sessions_dir.is_dir():
        try:
            with os.scandir(sessions_dir) as it:
                for entry in it:
                    if entry.name.startswith(".") or not entry.is_dir():
                        continue
                    meta_p = Path(entry.path) / "meta.json"
                    try:
                        mt = meta_p.stat().st_mtime if meta_p.is_file() else entry.stat().st_mtime
                    except OSError:
                        continue
                    if mt > best_mtime:
                        best_mtime = mt
                        best_sid = entry.name
        except OSError:
            best_sid = None

    if best_sid and max_age_s > 0 and (time.time() - best_mtime) > max_age_s:
        best_sid = None

    _GROK_BUILD_SID_CACHE[cache_key] = (now_mono, best_sid)
    return best_sid


def _resolve_mcp_shield_session() -> tuple[str | None, str | None]:
    """Resolve the active IDE conversation for MCP local_scout shield attribution."""
    explicit_bot = (os.environ.get("WBC_BOT_NAME") or "").strip().lower()
    if explicit_bot and explicit_bot != "antigravity":
        if explicit_bot in ("grok-build", "grok_build"):
            if "PYTEST_CURRENT_TEST" in os.environ and not os.environ.get("WBC_GROK_BUILD_SESSIONS_DIR"):
                return "grok-build", None
            return "grok-build", _resolve_latest_grok_build_session_id()
        return explicit_bot, None
    if os.environ.get("GROK_BUILD", "").strip().lower() in ("1", "true", "yes"):
        if "PYTEST_CURRENT_TEST" in os.environ and not os.environ.get("WBC_GROK_BUILD_SESSIONS_DIR"):
            return "grok-build", None
        return "grok-build", _resolve_latest_grok_build_session_id()
    if os.environ.get("CLAUDE_SESSION_ID") or os.environ.get("CURSOR_TRACE_ID"):
        return None, None
    try:
        from whole_body_compute.shield import detect_active_session_id

        resolved_sid = str(detect_active_session_id(bot_name="antigravity") or "").strip()
        if resolved_sid and resolved_sid not in ("default-session", "cli-standalone"):
            return "antigravity", resolved_sid
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        logging.getLogger(__name__).debug("mcp shield session lookup skipped: %s", exc)
    return None, None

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

_WARM_RECON_SCOUT: Any | None = None


def _get_warm_recon_scout() -> Any:
    """Return a module-level warm ReconScout instance to keep MCP scout calls <30ms."""
    global _WARM_RECON_SCOUT
    if _WARM_RECON_SCOUT is None:
        from whole_body_compute.local.scout import ReconScout

        _WARM_RECON_SCOUT = ReconScout()
    return _WARM_RECON_SCOUT


def _run_async(coro: Any) -> Any:
    """Execute a coroutine synchronously whether or not an event loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()

DEFAULT_UI_HTML_PATH = Path(__file__).parent / "ui" / "local_agents.html"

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
            "Warm <30ms in-process local code/log scout and multi-file batch AST symbol slicer. "
            "Pass `slices` (e.g. ['file.py:Symbol', 'file.py:10-50']) for exact AST slices, or "
            "`target` + optional `query`/`budget`/`max_tokens` for a compact token-saving digest. "
            "Stop scouting once a traceback or first slice locates the exact file:line — cap at "
            "1-2 calls per file and edit directly instead of looping on semantic queries."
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
                        "Failing pytest target, python command, or shell command to run "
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


class LocalAgentsMCPServer:
    """Stdio JSON-RPC 2.0 MCP App server for Whole Body Compute Local Agents."""

    _extract_initialize_roots = staticmethod(_extract_initialize_roots)

    def __init__(
        self,
        *,
        runs_log_path: str | Path | None = None,
        shadow_log_path: str | Path | None = None,
        ledger_path: str | Path | None = None,
        html_path: str | Path | None = None,
        http_probe_fn: Callable[[str, float], dict[str, Any]] | None = None,
        vitals_probe_fn: Callable[[], dict[str, Any]] | None = None,
        allowed_roots: Sequence[str | Path] | None = None,
        recon_scout: Any | None = None,
    ) -> None:
        self.runs_log_path = Path(runs_log_path).expanduser() if runs_log_path else None
        self.shadow_log_path = Path(shadow_log_path).expanduser() if shadow_log_path else None
        self.ledger_path = Path(ledger_path).expanduser() if ledger_path else None
        self.html_path = Path(html_path).expanduser() if html_path else None
        self._http_probe_fn = http_probe_fn or _default_http_probe
        self._vitals_probe_fn = vitals_probe_fn
        self._allowed_roots: tuple[Path, ...] | None = (
            tuple(Path(r).expanduser().resolve() for r in allowed_roots)
            if allowed_roots is not None
            else None
        )
        self._client_roots: list[Path] = []
        self._recon_scout = recon_scout
        self._ui_html_cache: tuple[str, int, int, str] | None = None

    def get_tools(self) -> list[dict[str, Any]]:
        return TOOLS

    def get_resources(self) -> list[dict[str, Any]]:
        return [
            {
                "uri": RESOURCE_URI,
                "name": "Local Agents",
                "description": "Whole Body Compute Local Agents side-pane UI",
                "mimeType": RESOURCE_MIME_TYPE,
                "_meta": RESOURCE_META,
            }
        ]

    def _resolve_ui_html_path(self) -> Path:
        candidate = wbc_path_env("WBC_LOCAL_AGENTS_APP_HTML")
        if candidate is not None and candidate.is_file():
            return candidate
        if self.html_path is not None and self.html_path.is_file():
            return self.html_path
        return DEFAULT_UI_HTML_PATH

    def read_resource(self, uri: str) -> dict[str, Any] | None:
        if uri != RESOURCE_URI:
            return None
        path = self._resolve_ui_html_path()
        path_key = str(path)
        try:
            st = path.stat()
            cache = self._ui_html_cache
            if (
                cache is not None
                and cache[0] == path_key
                and cache[1] == st.st_mtime_ns
                and cache[2] == st.st_size
            ):
                html_text = cache[3]
            else:
                html_text = path.read_text(encoding="utf-8")
                self._ui_html_cache = (path_key, st.st_mtime_ns, st.st_size, html_text)
        except OSError:
            self._ui_html_cache = None
            html_text = "<!doctype html><html><body><p>Local Agents UI missing.</p></body></html>"
        return {
            "contents": [
                {
                    "uri": RESOURCE_URI,
                    "mimeType": RESOURCE_MIME_TYPE,
                    "text": html_text,
                    "_meta": RESOURCE_META,
                }
            ]
        }

    def _collect_hardware_vitals(self) -> dict[str, Any]:
        if self._vitals_probe_fn is not None:
            return self._vitals_probe_fn()

        try:
            cache_dir = resolve_litert_cache_dir()
        except (OSError, RuntimeError, ValueError) as exc:
            cache_dir = f"unavailable ({exc})"

        try:
            drive_mounted = bool(is_external_models_drive_mounted())
        except (OSError, RuntimeError, ValueError):
            drive_mounted = False

        free_ram_gb = 0.0
        total_ram_gb = 0.0
        thermal_state = "UNKNOWN"
        swap_used_gb = 0.0
        try:
            tel = ThermalSupervisor().get_telemetry()
            free_ram_gb = round(float(getattr(tel, "free_ram_gb", 0.0) or 0.0), 2)
            total_ram_gb = round(float(getattr(tel, "total_ram_gb", 0.0) or 0.0), 2)
            thermal_state = str(getattr(tel, "thermal_state", "UNKNOWN") or "UNKNOWN")
            swap_used_gb = round(float(getattr(tel, "swap_used_gb", 0.0) or 0.0), 2)
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            logging.getLogger("whole_body_compute.mcp.local_agents_server").debug(
                "ThermalSupervisor telemetry unavailable: %s", exc
            )

        return {
            "litert_cache_dir": cache_dir,
            "unplugged_ready": True,
            "external_models_drive_mounted": drive_mounted,
            "free_ram_gb": free_ram_gb,
            "total_ram_gb": total_ram_gb,
            "thermal_state": thermal_state,
            "swap_used_gb": swap_used_gb,
        }

    def _fit_runs_payload(
        self,
        structured: dict[str, Any],
        *,
        max_bytes: int,
        text_builder: Callable[[dict[str, Any]], str],
    ) -> dict[str, Any]:
        runs = list(structured.get("runs") or [])
        while True:
            structured["runs"] = runs
            if "summary" in structured and isinstance(structured["summary"], dict):
                structured["summary"]["returned_runs"] = len(runs)
            result = {
                "isError": False,
                "content": [{"type": "text", "text": _sanitize_text(text_builder(structured))}],
                "structuredContent": structured,
            }
            if _json_byte_size(result) < max_bytes:
                return result
            if not runs:
                # Trim promotion_by_task if still too large
                summary = structured.get("summary")
                if isinstance(summary, dict) and summary.get("promotion_by_task"):
                    summary["promotion_by_task"] = {}
                    continue
                result["content"] = [{"type": "text", "text": "Local Agents summary ready."}]
                return result
            runs = runs[: max(0, len(runs) // 2)]

    def _tool_open_local_agents(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_limit = args.get("limit", 25)
        try:
            limit = max(1, min(100, int(raw_limit if raw_limit is not None else 25)))
        except (TypeError, ValueError):
            limit = 25
        task_type = str(args.get("task_type") or "").strip() or None

        merged = list_merged_local_runs(
            limit=limit,
            task_type=task_type,
            runs_log_path=self.runs_log_path,
            shadow_log_path=self.shadow_log_path,
            ledger_path=self.ledger_path,
        )
        summary = merged["summary"]
        compact_runs = [
            {
                "run_id": r["run_id"],
                "role": r["role"],
                "task_type": r["task_type"],
                "model": r["model"],
                "mode": r["mode"],
                "status": r["status"],
                "latency_ms": r["latency_ms"],
                "sla_ms": r["sla_ms"],
                "tokens_saved_est": r["tokens_saved_est"],
                "cost_usd": 0.0,
            }
            for r in merged["runs"]
        ]
        structured = _sanitize_value(
            {
                "summary": summary,
                "runs": compact_runs,
            }
        )

        def _make_text(payload: dict[str, Any]) -> str:
            s = payload["summary"]
            return (
                f"Local Agents: {s['total_runs']} runs "
                f"({s['running_count']} running, {s['pass_count']} pass, "
                f"{s['blocked_count']} blocked, {s['stale_count']} stale), "
                f"{s['total_tokens_saved_est']} est tokens saved ($0.00 cost)."
            )

        return self._fit_runs_payload(
            structured,
            max_bytes=MAX_OPEN_PAYLOAD_BYTES,
            text_builder=_make_text,
        )

    def _tool_app_list_local_runs(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_limit = args.get("limit", 40)
        try:
            limit = max(1, min(100, int(raw_limit if raw_limit is not None else 40)))
        except (TypeError, ValueError):
            limit = 40
        status = str(args.get("status") or "").strip() or None
        task_type = str(args.get("task_type") or "").strip() or None
        mode = str(args.get("mode") or "").strip() or None

        merged = list_merged_local_runs(
            limit=limit,
            status=status,
            task_type=task_type,
            mode=mode,
            runs_log_path=self.runs_log_path,
            shadow_log_path=self.shadow_log_path,
            ledger_path=self.ledger_path,
        )
        structured = _sanitize_value(merged)

        def _make_text(payload: dict[str, Any]) -> str:
            s = payload["summary"]
            return (
                f"Listed {s['returned_runs']} of {s['filtered_runs']} local runs "
                f"({s['running_count']} running)."
            )

        return self._fit_runs_payload(
            structured,
            max_bytes=MAX_APP_PAYLOAD_BYTES,
            text_builder=_make_text,
        )

    def _tool_app_get_daemon_vitals(self, _args: dict[str, Any]) -> dict[str, Any]:
        coder_probe = self._safe_http_probe("http://127.0.0.1:9379/health")
        router_probe = self._safe_http_probe("http://127.0.0.1:9380/health")
        hw = self._collect_hardware_vitals()

        structured = _sanitize_value(
            {
                "checked_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "daemons": {
                    "body_coder_mlx": {
                        "port": 9379,
                        "url": "http://127.0.0.1:9379/health",
                        **coder_probe,
                    },
                    "specialist_router": {
                        "port": 9380,
                        "url": "http://127.0.0.1:9380/health",
                        **router_probe,
                    },
                },
                "storage": {
                    "litert_cache_dir": hw.get("litert_cache_dir", ""),
                    "unplugged_ready": bool(hw.get("unplugged_ready", True)),
                    "external_models_drive_mounted": bool(
                        hw.get("external_models_drive_mounted", False)
                    ),
                },
                "hardware": {
                    "free_ram_gb": hw.get("free_ram_gb", 0.0),
                    "total_ram_gb": hw.get("total_ram_gb", 0.0),
                    "thermal_state": hw.get("thermal_state", "UNKNOWN"),
                    "swap_used_gb": hw.get("swap_used_gb", 0.0),
                },
            }
        )
        text = (
            f"Daemons: :9379={'up' if coder_probe.get('reachable') else 'down'}, "
            f":9380={'up' if router_probe.get('reachable') else 'down'} | "
            f"Thermal={structured['hardware']['thermal_state']} | "
            f"Free RAM={structured['hardware']['free_ram_gb']} GB"
        )
        return {
            "isError": False,
            "content": [{"type": "text", "text": _sanitize_text(text)}],
            "structuredContent": structured,
        }

    def _safe_http_probe(self, url: str) -> dict[str, Any]:
        try:
            res = self._http_probe_fn(url, HTTP_PROBE_TIMEOUT_S)
            if isinstance(res, dict):
                return res
            return {"reachable": False, "status_code": None}
        except (OSError, TimeoutError, RuntimeError, ValueError) as exc:
            return {"reachable": False, "status_code": None, "error": str(exc)[:160]}

    def _tool_app_get_run_detail(self, args: dict[str, Any]) -> dict[str, Any]:
        run_id = str(args.get("run_id") or "").strip()
        if not run_id:
            return {
                "isError": True,
                "content": [{"type": "text", "text": "Missing required argument: run_id"}],
                "structuredContent": {"error": "missing_run_id"},
            }

        detail = get_local_run_detail(
            run_id,
            runs_log_path=self.runs_log_path,
            shadow_log_path=self.shadow_log_path,
            ledger_path=self.ledger_path,
        )
        if detail is None:
            safe_id = _sanitize_text(run_id)
            return {
                "isError": True,
                "content": [{"type": "text", "text": f"Run not found: {safe_id}"}],
                "structuredContent": {"error": "not_found", "run_id": safe_id},
            }

        result = {
            "isError": False,
            "content": [
                {
                    "type": "text",
                    "text": _sanitize_text(
                        f"Run {detail['run_id']}: {detail['role']} [{detail['status']}] "
                        f"({detail['model']}, {detail['latency_ms']} ms)"
                    ),
                }
            ],
            "structuredContent": detail,
        }

        # Enforce hard < 128 KB bound by progressively trimming large preview fields if needed.
        if _json_byte_size(result) >= MAX_APP_PAYLOAD_BYTES:
            for cap in (4000, 1000, 256):
                trimmed = self._trim_detail_strings(detail, cap)
                result["structuredContent"] = trimmed
                if _json_byte_size(result) < MAX_APP_PAYLOAD_BYTES:
                    break
            if _json_byte_size(result) >= MAX_APP_PAYLOAD_BYTES:
                result["structuredContent"] = {
                    "run_id": detail["run_id"],
                    "role": detail["role"],
                    "task_type": detail["task_type"],
                    "model": detail["model"],
                    "engine": detail["engine"],
                    "mode": detail["mode"],
                    "status": detail["status"],
                    "latency_ms": detail["latency_ms"],
                    "truncated": True,
                }
        return result

    @staticmethod
    def _trim_detail_strings(value: Any, max_chars: int) -> Any:
        if isinstance(value, str):
            return value if len(value) <= max_chars else value[: max_chars - 3] + "..."
        if isinstance(value, dict):
            return {k: LocalAgentsMCPServer._trim_detail_strings(v, max_chars) for k, v in value.items()}
        if isinstance(value, list):
            return [LocalAgentsMCPServer._trim_detail_strings(v, max_chars) for v in value[:50]]
        return value

    def _get_allowed_scout_roots(self) -> tuple[Path, ...]:
        if self._allowed_roots is not None:
            return self._allowed_roots

        candidates: list[Path] = []

        def _add_dir(raw: str | Path | None) -> None:
            if not raw:
                return
            try:
                raw_str = str(raw).strip()
                if raw_str.startswith("file://"):
                    parsed = urllib.parse.urlparse(raw_str)
                    raw_str = urllib.parse.unquote(parsed.path) if parsed.path else raw_str[7:]
                p = Path(os.path.expanduser(raw_str)).resolve()
                if not p.is_dir() and "%" in raw_str:
                    unquoted = urllib.parse.unquote(raw_str)
                    if unquoted != raw_str:
                        p = Path(os.path.expanduser(unquoted)).resolve()
                if p.is_dir() and p != Path("/"):
                    candidates.append(p)
            except (OSError, RuntimeError, ValueError):
                pass

        for client_root in self._client_roots:
            _add_dir(client_root)

        env_ws = wbc_str_env("WBC_WORKSPACE_ROOT")
        if env_ws:
            _add_dir(env_ws)

        env_extra = wbc_str_env("WBC_MCP_ALLOWED_ROOTS")
        if env_extra:
            for item in env_extra.split(os.pathsep):
                item = item.strip()
                if item:
                    _add_dir(item)

        cwd: Path | None = None
        try:
            cwd = Path.cwd().resolve()
        except (OSError, RuntimeError):
            cwd = None
        env_repo = wbc_str_env("WBC_REPO_ROOT")

        if cwd is not None and ".gemini/config/plugins" not in cwd.as_posix() and cwd != Path("/"):
            _add_dir(cwd)
            if env_repo:
                _add_dir(env_repo)
        else:
            if env_repo:
                _add_dir(env_repo)
            if cwd is not None:
                _add_dir(cwd)

        try:
            home = Path.home().resolve()
            _add_dir(home / "Projects")
            _add_dir(home / ".gemini" / "antigravity" / "brain")
            _add_dir(home / ".whole_body_compute")
        except (OSError, RuntimeError):
            pass

        try:
            _add_dir(Path(tempfile.gettempdir()))
        except (OSError, RuntimeError):
            pass
        _add_dir(Path("/tmp"))

        deduped: list[Path] = []
        seen: set[Path] = set()
        for root in candidates:
            if root not in seen:
                seen.add(root)
                deduped.append(root)
        return tuple(deduped)

    def _validate_scout_path(self, raw_path: str) -> tuple[Path | None, str | None, str | None]:
        cleaned = str(raw_path or "").strip()
        if not cleaned or "\x00" in cleaned:
            return None, "invalid_path", "Invalid empty or malformed path."
        if cleaned.startswith("file://"):
            parsed = urllib.parse.urlparse(cleaned)
            cleaned = urllib.parse.unquote(parsed.path) if parsed.path else cleaned[7:]
            if not cleaned or "\x00" in cleaned:
                return None, "invalid_path", "Invalid empty or malformed path."

        roots = self._get_allowed_scout_roots()
        base_root = roots[0] if roots else Path.cwd().resolve()

        def _resolve_candidate(path_str: str) -> Path:
            candidate = Path(os.path.expanduser(path_str))
            if not candidate.is_absolute():
                if ".." not in Path(path_str).parts:
                    matched_rel = next(
                        ((r / candidate) for r in roots if (r / candidate).exists()),
                        None,
                    )
                    candidate = matched_rel if matched_rel is not None else (base_root / candidate)
                else:
                    candidate = base_root / candidate
            return candidate.resolve()

        try:
            resolved = _resolve_candidate(cleaned)
            if not resolved.exists() and "%" in cleaned:
                unquoted = urllib.parse.unquote(cleaned)
                if "\x00" in unquoted:
                    return None, "invalid_path", "Invalid empty or malformed path."
                if unquoted != cleaned:
                    unquoted_resolved = _resolve_candidate(unquoted)
                    if unquoted_resolved.exists() or unquoted_resolved.parent.exists():
                        resolved = unquoted_resolved
        except (OSError, RuntimeError, ValueError) as exc:
            return None, "invalid_path", f"Could not resolve path: {_sanitize_text(str(exc))}"

        blocked_prefixes: list[Path] = list(_BLOCKED_SYSTEM_PREFIXES)
        try:
            home = Path.home().resolve()
            blocked_prefixes.extend(
                [
                    home / ".ssh",
                    home / ".aws",
                    home / ".gnupg",
                    home / ".kube",
                    home / ".config" / "gh",
                    home / ".docker",
                    home / "Library" / "Keychains",
                ]
            )
        except (OSError, RuntimeError):
            logging.getLogger("whole_body_compute.mcp.local_agents_server").debug(
                "Unable to resolve home directory for sensitive prefix check"
            )

        explicit_roots = self._allowed_roots or ()
        for blocked in blocked_prefixes:
            try:
                blocked_res = blocked.resolve()
            except OSError:
                blocked_res = blocked
            if (resolved == blocked_res or resolved.is_relative_to(blocked_res)) and not any(
                er == blocked_res or er.is_relative_to(blocked_res)
                for er in explicit_roots
            ):
                safe_p = _sanitize_text(cleaned)
                return (
                    None,
                    "path_outside_workspace",
                    f"Access denied: path is outside allowed workspace roots ({safe_p}).",
                )

        if not any(resolved == root or resolved.is_relative_to(root) for root in roots):
            safe_p = _sanitize_text(cleaned)
            return (
                None,
                "path_outside_workspace",
                f"Access denied: path escapes allowed workspace roots ({safe_p}).",
            )

        if not resolved.exists():
            safe_p = _sanitize_text(cleaned)
            return None, "not_found", f"Target path does not exist: {safe_p}"

        return resolved, None, None

    @staticmethod
    def _fit_scout_payload(
        text_output: str,
        structured: dict[str, Any],
        *,
        max_bytes: int = MAX_SCOUT_PAYLOAD_BYTES,
        is_error: bool = False,
    ) -> dict[str, Any]:
        sanitized_text = _sanitize_text(text_output)
        sanitized_struct = _sanitize_value(structured)
        result = {
            "isError": is_error,
            "content": [{"type": "text", "text": sanitized_text}],
            "structuredContent": sanitized_struct,
        }
        if _json_byte_size(result) < max_bytes:
            return result

        sanitized_struct["truncated"] = True
        suffix = "\n... [truncated to stay < 64 KB MCP payload cap]"
        overhead = _json_byte_size(
            {
                "isError": is_error,
                "content": [{"type": "text", "text": suffix}],
                "structuredContent": sanitized_struct,
            }
        )
        budget_bytes = max(256, max_bytes - overhead - 256)
        encoded = sanitized_text.encode("utf-8")
        trimmed_text = encoded[:budget_bytes].decode("utf-8", errors="ignore") + suffix
        result["content"] = [{"type": "text", "text": trimmed_text}]

        while _json_byte_size(result) >= max_bytes and len(trimmed_text) > 128:
            cut = max(64, len(trimmed_text) // 2)
            trimmed_text = trimmed_text[:cut] + suffix
            result["content"] = [{"type": "text", "text": trimmed_text}]

        if _json_byte_size(result) >= max_bytes and isinstance(sanitized_struct.get("slices"), list):
            total_slices = len(sanitized_struct["slices"])
            while _json_byte_size(result) >= max_bytes and sanitized_struct["slices"]:
                keep = len(sanitized_struct["slices"]) // 2
                sanitized_struct["slices"] = sanitized_struct["slices"][:keep]
                sanitized_struct["slices_omitted"] = total_slices - keep
        return result

    def _tool_local_scout(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_slices = args.get("slices")
        slices: list[str] = []
        if isinstance(raw_slices, (list, tuple)):
            slices = [str(item).strip() for item in raw_slices if str(item).strip()]
        elif isinstance(raw_slices, str) and raw_slices.strip():
            slices = [raw_slices.strip()]

        raw_target = str(args.get("target") or "").strip()
        localize_cmd = str(args.get("localize_cmd") or "").strip()
        query = str(args.get("query") or "").strip() or DEFAULT_SCOUT_QUERY
        raw_budget = str(args.get("budget") or "auto").strip().lower()
        budget = raw_budget if raw_budget in SCOUT_VALID_BUDGETS else "auto"

        max_tokens: int | None = None
        if args.get("max_tokens") is not None:
            try:
                max_tokens = max(100, min(16_000, int(args["max_tokens"])))
            except (TypeError, ValueError):
                return {
                    "isError": True,
                    "content": [{"type": "text", "text": "Invalid max_tokens: expected integer."}],
                    "structuredContent": {"error": "invalid_max_tokens"},
                }

        if localize_cmd:
            raw_pass = args.get("pass_cmd")
            pass_cmd: str | list[str] | None = None
            if isinstance(raw_pass, (list, tuple)):
                parsed_pass = [str(item).strip() for item in raw_pass if str(item).strip()]
                pass_cmd = parsed_pass or None
            elif isinstance(raw_pass, str) and raw_pass.strip():
                pass_cmd = raw_pass.strip()

            raw_top_k = args.get("top_k")
            try:
                top_k = max(1, min(20, int(raw_top_k))) if raw_top_k is not None else 6
            except (TypeError, ValueError):
                top_k = 6

            if raw_target:
                resolved_target, err_code, err_msg = self._validate_scout_path(raw_target)
                if err_code or resolved_target is None:
                    return {
                        "isError": True,
                        "content": [{"type": "text", "text": err_msg or "Invalid target path."}],
                        "structuredContent": {"error": err_code or "invalid_path"},
                    }
                resolved_root = resolved_target if resolved_target.is_dir() else resolved_target.parent
            else:
                resolved_root = Path.cwd().resolve()

            return self._tool_local_scout_localize(
                localize_cmd=localize_cmd,
                pass_cmd=pass_cmd,
                resolved_root=resolved_root,
                top_k=top_k,
                budget=budget,
                max_tokens=max_tokens,
            )

        if slices:
            return self._tool_local_scout_slices(slices, max_tokens=max_tokens)

        if not raw_target:
            return {
                "isError": True,
                "content": [
                    {
                        "type": "text",
                        "text": "Missing required argument: provide `target`, `slices`, or `localize_cmd`.",
                    }
                ],
                "structuredContent": {"error": "missing_target_or_slices"},
            }

        docker_tmp_root: Path | None = None
        from whole_body_compute.local.docker_scout import (
            is_docker_uri,
            stage_docker_target,
        )

        if is_docker_uri(raw_target):
            resolved_target, docker_tmp_root, err_code, err_msg = stage_docker_target(raw_target)
        else:
            resolved_target, err_code, err_msg = self._validate_scout_path(raw_target)

        if err_code or resolved_target is None:
            if docker_tmp_root is not None:
                shutil.rmtree(docker_tmp_root, ignore_errors=True)
            return {
                "isError": True,
                "content": [{"type": "text", "text": err_msg or "Invalid target path."}],
                "structuredContent": {"error": err_code or "invalid_path"},
            }

        try:
            return self._tool_local_scout_resolved(
                resolved_target=resolved_target,
                display_target=raw_target if docker_tmp_root is not None else str(resolved_target),
                query=query,
                budget=budget,
                max_tokens=max_tokens,
                skip_path_cache=docker_tmp_root is not None,
            )
        finally:
            if docker_tmp_root is not None:
                shutil.rmtree(docker_tmp_root, ignore_errors=True)

    def _tool_local_scout_resolved(
        self,
        *,
        resolved_target: Path,
        display_target: str,
        query: str,
        budget: str,
        max_tokens: int | None,
        skip_path_cache: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()

        # Zero-read path+mtime+size digest cache check BEFORE reading target file bytes
        if not skip_path_cache and resolved_target.is_file():
            try:
                from whole_body_compute.local.scout import (
                    _normalize_scout_query_scope,
                    get_fresh_file_digest,
                )

                norm_scope = _normalize_scout_query_scope(query)
                cached_digest = get_fresh_file_digest(resolved_target, query_scope=norm_scope)
                if cached_digest is not None and str(cached_digest.get("findings") or "").strip():
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    raw_tok = int(cached_digest.get("input_tokens_est") or 0)
                    out_tok = int(cached_digest.get("output_tokens") or 0)
                    saved_tok = int(cached_digest.get("tokens_saved") or max(0, raw_tok - out_tok))
                    savings_pct = round((saved_tok / raw_tok) * 100.0, 1) if raw_tok > 0 else 0.0
                    base_model = str(cached_digest.get("model_name") or "local_scout").replace(" [path-cache]", "")
                    try:
                        from whole_body_compute.shield import record_shield_event

                        mcp_bot, mcp_sid = _resolve_mcp_shield_session()
                        record_shield_event(
                            event_type="scout_path_cache_served",
                            target=str(resolved_target),
                            raw_tokens_est=raw_tok,
                            compressed_tokens_est=out_tok,
                            tokens_saved=saved_tok,
                            latency_ms=latency_ms,
                            bot_name=mcp_bot,
                            session_id=mcp_sid,
                            model_name=base_model,
                            action_mode="mcp_path_cache_hit",
                        )
                    except Exception as exc:  # noqa: BLE001
                        logging.getLogger(__name__).debug(
                            "local_scout path-cache telemetry skipped: %s", exc
                        )
                    structured = {
                        "mode": "scout",
                        "target": str(resolved_target),
                        "query": query,
                        "budget": budget,
                        "model_name": f"{base_model} [path-cache]",
                        "ingress_mode": "scout_path_cache_served",
                        "is_local": True,
                        "cache_hit": True,
                        "latency_ms": latency_ms,
                        "input_tokens_est": raw_tok,
                        "output_tokens": out_tok,
                        "tokens_saved": saved_tok,
                        "savings_pct": savings_pct,
                        "truncated": False,
                    }
                    return self._fit_scout_payload(
                        str(cached_digest["findings"]),
                        structured,
                        max_bytes=MAX_SCOUT_PAYLOAD_BYTES,
                    )
            except Exception as exc:  # noqa: BLE001
                logging.getLogger(__name__).debug(
                    "local_scout path-cache lookup skipped: %s", exc
                )

        scout = self._recon_scout if self._recon_scout is not None else _get_warm_recon_scout()
        try:
            res = _run_async(
                scout.scout(
                    resolved_target,
                    query=query,
                    budget=budget,
                    max_tokens=max_tokens,
                )
            )
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            safe_err = _sanitize_text(f"{type(exc).__name__}: {exc}")
            return {
                "isError": True,
                "content": [{"type": "text", "text": f"local_scout failed: {safe_err}"}],
                "structuredContent": {"error": "scout_exception", "detail": safe_err},
            }

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if getattr(res, "error", None):
            safe_err = _sanitize_text(str(res.error))
            return {
                "isError": True,
                "content": [{"type": "text", "text": f"local_scout error: {safe_err}"}],
                "structuredContent": {
                    "error": "scout_error",
                    "detail": safe_err,
                    "target": str(resolved_target),
                    "latency_ms": latency_ms,
                },
            }

        structured = {
            "mode": "scout",
            "target": display_target,
            "query": query,
            "budget": getattr(res, "budget", budget),
            "model_name": getattr(res, "model_name", "local_scout"),
            "ingress_mode": getattr(res, "ingress_mode", "unified_ram"),
            "is_local": bool(getattr(res, "is_local", True)),
            "latency_ms": latency_ms,
            "input_tokens_est": int(getattr(res, "input_tokens_est", 0) or 0),
            "output_tokens": int(getattr(res, "output_tokens", 0) or 0),
            "tokens_saved": int(getattr(res, "tokens_saved", 0) or 0),
            "savings_pct": float(getattr(res, "savings_pct", 0.0) or 0.0),
            "truncated": False,
        }
        return self._fit_scout_payload(
            str(getattr(res, "findings", "") or ""),
            structured,
            max_bytes=MAX_SCOUT_PAYLOAD_BYTES,
        )

    def _tool_local_scout_slices(
        self,
        slices: list[str],
        *,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        roots = self._get_allowed_scout_roots()
        base_root = roots[0] if roots else Path.cwd().resolve()

        from whole_body_compute.local.docker_scout import (
            is_docker_uri,
            stage_docker_target,
        )

        validated_specs: list[str] = []
        unique_files: dict[Path, Path] = {}
        per_file_display: dict[Path, str] = {}
        per_file_raw_tok: dict[Path, int] = {}
        docker_tmp_roots: list[Path] = []
        docker_stage_cache: dict[str, Path] = {}
        try:
            for spec in slices:
                if ":" not in spec:
                    safe_spec = _sanitize_text(spec)
                    return {
                        "isError": True,
                        "content": [
                            {
                                "type": "text",
                                "text": f"Invalid slice spec '{safe_spec}'. Expected 'file:Symbol' or 'file:start-end'.",
                            }
                        ],
                        "structuredContent": {"error": "invalid_slice_spec", "spec": safe_spec},
                    }
                file_part, target_part = spec.rsplit(":", 1)
                if is_docker_uri(file_part):
                    if file_part in docker_stage_cache:
                        resolved_file = docker_stage_cache[file_part]
                        err_code, err_msg = None, None
                    else:
                        resolved_file, tmp_root, err_code, err_msg = stage_docker_target(file_part)
                        if tmp_root is not None:
                            docker_tmp_roots.append(tmp_root)
                        if resolved_file is not None and not err_code:
                            docker_stage_cache[file_part] = resolved_file
                else:
                    resolved_file, err_code, err_msg = self._validate_scout_path(file_part)
                if err_code or resolved_file is None:
                    return {
                        "isError": True,
                        "content": [{"type": "text", "text": err_msg or "Invalid slice path."}],
                        "structuredContent": {"error": err_code or "invalid_path"},
                    }
                if not resolved_file.is_file():
                    safe_p = _sanitize_text(file_part)
                    return {
                        "isError": True,
                        "content": [{"type": "text", "text": f"Slice target is not a file: {safe_p}"}],
                        "structuredContent": {"error": "not_a_file"},
                    }
                unique_files[resolved_file] = resolved_file
                per_file_display.setdefault(resolved_file, file_part)
                validated_specs.append(f"{resolved_file}:{target_part}")

            from whole_body_compute.local.symbols import extract_batch_symbol_slices

            eff_char_cap = (
                min(MAX_INLINE_SLICE_CHARS, max(400, max_tokens * 4))
                if max_tokens is not None
                else MAX_INLINE_SLICE_CHARS
            )
            t0 = time.perf_counter()
            res = extract_batch_symbol_slices(
                validated_specs,
                root_dir=base_root,
                max_total_chars=eff_char_cap,
                max_total_lines=MAX_INLINE_SLICE_LINES,
            )
            slice_dur_ms = max(1, int((time.perf_counter() - t0) * 1000))
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            raw_file_tok = 0
            for fpath in unique_files.values():
                try:
                    f_raw = max(1, fpath.stat().st_size // 4)
                    per_file_raw_tok[fpath] = f_raw
                    raw_file_tok += f_raw
                except OSError:
                    pass
        finally:
            for tmp_root in docker_tmp_roots:
                shutil.rmtree(tmp_root, ignore_errors=True)

        formatted = str(res.get("formatted", "") or "")
        truncated = bool(res.get("truncated", False))
        if len(formatted) > eff_char_cap:
            note = "\n... [truncated to inline budget]"
            formatted = formatted[: max(0, eff_char_cap - len(note))].rstrip() + note
            truncated = True

        out_tok = max(1, len(formatted) // 4) if formatted else 0
        raw_tok = max(out_tok, raw_file_tok)
        saved_tok = max(0, raw_tok - out_tok)
        sav_pct = round((saved_tok / raw_tok) * 100.0, 1) if raw_tok > 0 else 0.0

        slice_entries = res.get("slices") if isinstance(res.get("slices"), dict) else {}
        any_ok = any(
            isinstance(v, dict) and v.get("status") == "ok"
            for v in slice_entries.values()
        )
        slice_success = bool(any_ok or not slice_entries)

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
                success=slice_success,
                target=",".join(slices)[:120],
                notes="mcp:local_scout",
            )
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            logging.getLogger("whole_body_compute.mcp.local_agents_server").debug(
                "local_scout slice telemetry skipped: %s", exc
            )

        if slice_success:
            try:
                from whole_body_compute.finops.shield.constants import (
                    HARNESS_FILE_TOKEN_CEILINGS,
                )
                from whole_body_compute.shield import record_shield_event

                mcp_bot, mcp_sid = _resolve_mcp_shield_session()
                file_ceiling = int(HARNESS_FILE_TOKEN_CEILINGS.get(mcp_bot, 11_520))
                ok_file_strs = {
                    spec_k.rsplit(":", 1)[0]
                    for spec_k, info in slice_entries.items()
                    if isinstance(info, dict) and info.get("status") == "ok" and ":" in spec_k
                }
                eligible_files = (
                    {fp: raw for fp, raw in per_file_raw_tok.items() if str(fp) in ok_file_strs}
                    if ok_file_strs
                    else per_file_raw_tok
                )
                if eligible_files:
                    n_files = len(eligible_files)
                    base_out, rem_out = divmod(out_tok, n_files)
                    for idx_f, (fpath, f_raw) in enumerate(eligible_files.items()):
                        f_out = base_out + (1 if idx_f < rem_out else 0)
                        f_raw_eff = max(f_out, min(f_raw, file_ceiling))
                        f_saved = max(0, f_raw_eff - f_out)
                        f_target = per_file_display.get(fpath) or str(fpath)
                        record_shield_event(
                            event_type="ast_slice_gate",
                            target=f_target,
                            raw_tokens_est=f_raw_eff,
                            compressed_tokens_est=f_out,
                            tokens_saved=f_saved,
                            secrets_blocked=0,
                            latency_ms=float(slice_dur_ms),
                            bot_name=mcp_bot,
                            session_id=mcp_sid,
                            action_mode="mcp_batch_slice",
                        )
                else:
                    shield_target = str(slices[0]) if len(slices) == 1 else ",".join(slices)[:120]
                    fb_raw_eff = max(out_tok, min(raw_tok, file_ceiling * max(1, len(per_file_raw_tok))))
                    fb_saved = max(0, fb_raw_eff - out_tok)
                    record_shield_event(
                        event_type="ast_slice_gate",
                        target=shield_target,
                        raw_tokens_est=fb_raw_eff,
                        compressed_tokens_est=out_tok,
                        tokens_saved=fb_saved,
                        secrets_blocked=0,
                        latency_ms=float(slice_dur_ms),
                        bot_name=mcp_bot,
                        session_id=mcp_sid,
                        action_mode="mcp_batch_slice",
                    )
            except (OSError, RuntimeError, ValueError, TypeError) as exc:
                logging.getLogger("whole_body_compute.mcp.local_agents_server").debug(
                    "local_scout shield_event skipped: %s", exc
                )

        compact_slices: list[dict[str, Any]] = []
        for spec_key, info in slice_entries.items():
            if not isinstance(info, dict):
                continue
            compact_slices.append(
                {
                    "spec": spec_key,
                    "status": info.get("status"),
                    "type": info.get("type"),
                    "symbol": info.get("symbol"),
                    "start_line": info.get("start_line"),
                    "end_line": info.get("end_line"),
                    "line_count": info.get("line_count"),
                    "reason": info.get("reason"),
                }
            )

        structured = {
            "mode": "slices",
            "count": int(res.get("count", len(compact_slices)) or 0),
            "total_lines": int(res.get("total_lines", 0) or 0),
            "slices": compact_slices,
            "model_name": "deterministic-ast-slice [sub-5ms]",
            "is_local": True,
            "latency_ms": latency_ms,
            "input_tokens_est": raw_tok,
            "output_tokens": out_tok,
            "tokens_saved": saved_tok,
            "savings_pct": sav_pct,
            "truncated": truncated,
        }
        return self._fit_scout_payload(
            formatted,
            structured,
            max_bytes=MAX_SCOUT_PAYLOAD_BYTES,
        )

    def _tool_local_scout_localize(
        self,
        *,
        localize_cmd: str,
        pass_cmd: str | list[str] | None,
        resolved_root: Path,
        top_k: int,
        budget: str = "auto",
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Run zero-cost SBFL localization + batch AST symbol slicing."""
        t0 = time.perf_counter()

        try:
            from whole_body_compute.local.scout import scout_localize  # type: ignore[attr-defined]
        except ImportError:
            scout_localize = None

        report_dict: dict[str, Any] = {}
        slice_entries: dict[str, Any] = {}
        formatted = ""
        raw_tok = 0
        out_tok = 0
        saved_tok = 0
        sav_pct = 0.0
        used_scout_localize = False
        sbfl_exception_err = ""

        if callable(scout_localize):
            try:
                loc_out = scout_localize(
                    localize_cmd,
                    pass_cmd=pass_cmd,
                    repo_root=resolved_root,
                    top_k=top_k,
                    budget=budget,
                    max_tokens=max_tokens,
                )
                if isinstance(loc_out, dict):
                    if loc_out.get("status") == "error" or loc_out.get("error"):
                        sbfl_exception_err = str(
                            loc_out.get("error")
                            or loc_out.get("reason")
                            or "SBFL localization failed."
                        ).strip()
                        used_scout_localize = True
                    else:
                        raw_report = loc_out.get("report")
                        if isinstance(raw_report, dict):
                            report_dict = raw_report
                        elif hasattr(raw_report, "to_dict"):
                            report_dict = raw_report.to_dict()
                        raw_slices = loc_out.get("slices")
                        if isinstance(raw_slices, dict):
                            slice_entries = raw_slices
                        elif isinstance(loc_out.get("slice_result"), dict):
                            maybe_s = loc_out["slice_result"].get("slices")
                            if isinstance(maybe_s, dict):
                                slice_entries = maybe_s
                        formatted = str(loc_out.get("formatted") or loc_out.get("text") or "")
                        raw_tok = int(loc_out.get("raw_full_tokens") or 0)
                        out_tok = int(loc_out.get("emitted_tokens") or 0)
                        saved_tok = int(loc_out.get("tokens_saved") or 0)
                        sav_pct = float(loc_out.get("savings_pct") or 0.0)
                        used_scout_localize = bool(
                            report_dict or loc_out.get("status") == "skipped"
                        )
            except Exception as exc:  # noqa: BLE001
                logging.getLogger("whole_body_compute.mcp.local_agents_server").debug(
                    "scout_localize fallback to direct run_sbfl: %s", exc
                )
                report_dict = {}
                formatted = ""

        if not used_scout_localize:
            try:
                from whole_body_compute.local.sbfl import run_sbfl
                from whole_body_compute.local.symbols import extract_batch_symbol_slices

                report = run_sbfl(
                    localize_cmd,
                    pass_cmd=pass_cmd,
                    repo_root=resolved_root,
                    top_k=top_k,
                )
                report_dict = report.to_dict()
                slice_res: dict[str, Any] = {}
                if report.slice_specs:
                    slice_res = extract_batch_symbol_slices(
                        report.slice_specs,
                        root_dir=resolved_root,
                    )
                raw_slices = slice_res.get("slices")
                if isinstance(raw_slices, dict):
                    slice_entries = raw_slices
                header = report.format_header()
                slice_text = str(slice_res.get("formatted", "") or "").strip()
                formatted = f"{header}\n\n{slice_text}" if slice_text else header
            except Exception as exc:  # noqa: BLE001
                sbfl_exception_err = f"{type(exc).__name__}: {exc}"
                report_dict = {}
                slice_entries = {}
                formatted = ""

        suspects = report_dict.get("suspects", [])
        if not isinstance(suspects, list):
            suspects = []
        error_summary = str(report_dict.get("error_summary") or "").strip()
        timed_out = bool(report_dict.get("timed_out", False))

        if sbfl_exception_err or (not suspects and (error_summary or timed_out)):
            loc_status = "sbfl_error"
            err_msg = sbfl_exception_err or error_summary or "SBFL localization timed out."
            is_error = True
            formatted = f"SBFL localization error for `{localize_cmd}`: {err_msg}"
        elif not suspects:
            loc_status = "sbfl_empty"
            err_msg = ""
            is_error = False
            if not formatted.strip():
                formatted = f"No SBFL suspects captured for `{localize_cmd}`."
        else:
            loc_status = "ok"
            err_msg = ""
            is_error = False

        truncated = False
        if max_tokens is not None:
            char_cap = max(400, max_tokens * 4)
            if len(formatted) > char_cap:
                formatted = formatted[:char_cap] + "\n... [truncated to max_tokens budget]"
                truncated = True

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        compact_slices: list[dict[str, Any]] = []
        for spec_key, info in slice_entries.items():
            if not isinstance(info, dict):
                continue
            compact_slices.append(
                {
                    "spec": spec_key,
                    "status": info.get("status"),
                    "type": info.get("type"),
                    "symbol": info.get("symbol"),
                    "start_line": info.get("start_line"),
                    "end_line": info.get("end_line"),
                    "line_count": info.get("line_count"),
                    "reason": info.get("reason"),
                }
            )

        if not out_tok and formatted:
            out_tok = max(1, len(formatted) // 4)
        sbfl_mode = str(report_dict.get("mode") or "")
        structured = {
            "mode": "localize",
            "status": loc_status,
            "sbfl_mode": sbfl_mode,
            "repo_root": str(resolved_root),
            "localize_cmd": str(report_dict.get("localize_cmd") or localize_cmd),
            "pass_cmd": report_dict.get("pass_cmd"),
            "error": err_msg,
            "total_failing": int(report_dict.get("total_failing") or 0),
            "total_passing": int(report_dict.get("total_passing") or 0),
            "elapsed_ms": report_dict.get("elapsed_ms", latency_ms),
            "latency_ms": latency_ms,
            "suspects": suspects,
            "slice_specs": report_dict.get("slice_specs", []),
            "slices": compact_slices,
            "error_summary": error_summary,
            "timed_out": timed_out,
            "model_name": f"deterministic-sbfl [{sbfl_mode or 'sbfl'}]",
            "is_local": True,
            "input_tokens_est": raw_tok,
            "output_tokens": out_tok,
            "tokens_saved": saved_tok,
            "savings_pct": sav_pct,
            "truncated": truncated,
        }
        return self._fit_scout_payload(
            formatted,
            structured,
            max_bytes=MAX_SCOUT_PAYLOAD_BYTES,
            is_error=is_error,
        )

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = arguments if isinstance(arguments, dict) else {}
        if name == "open_local_agents":
            return self._tool_open_local_agents(args)
        if name == "local_scout":
            return self._tool_local_scout(args)
        if name == "app_list_local_runs":
            return self._tool_app_list_local_runs(args)
        if name == "app_get_daemon_vitals":
            return self._tool_app_get_daemon_vitals(args)
        if name == "app_get_run_detail":
            return self._tool_app_get_run_detail(args)
        safe_name = _sanitize_text(str(name))
        return {
            "isError": True,
            "content": [{"type": "text", "text": f"Unknown tool: {safe_name}"}],
            "structuredContent": {"error": "unknown_tool", "tool": safe_name},
        }

    def handle_rpc_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        if not isinstance(msg, dict):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request"},
            }
        method = str(msg.get("method") or "")
        msg_id = msg.get("id")

        if method == "initialize":
            params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
            self._client_roots = _extract_initialize_roots(params)
            proto = str(params.get("protocolVersion") or "2024-11-05")
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {}, "resources": {}},
                    "serverInfo": {"name": SERVER_NAME, "version": __version__},
                },
            }
        if method.startswith("notifications/"):
            return None
        if method == "ping":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": self.get_tools()}}
        if method == "tools/call":
            params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
            tool_name = str(params.get("name") or "")
            tool_args = params.get("arguments")
            res = self.call_tool(tool_name, tool_args if isinstance(tool_args, dict) else {})
            return {"jsonrpc": "2.0", "id": msg_id, "result": res}
        if method == "resources/list":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"resources": self.get_resources()}}
        if method == "resources/read":
            params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
            uri = str(params.get("uri") or "")
            res = self.read_resource(uri)
            if res is None:
                if msg_id is not None:
                    return {
                        "jsonrpc": "2.0",
                        "id": msg_id,
                        "error": {"code": -32002, "message": f"Resource not found: {uri}"},
                    }
                return None
            return {"jsonrpc": "2.0", "id": msg_id, "result": res}

        if msg_id is not None:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        return None

    def run_stdio(
        self,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
    ) -> None:
        in_stream = stdin if stdin is not None else sys.stdin
        out_stream = stdout if stdout is not None else sys.stdout
        for line in in_stream:
            raw = line.strip()
            if not raw:
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                out_stream.write(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {"code": -32700, "message": "Parse error"},
                        }
                    )
                    + "\n"
                )
                out_stream.flush()
                continue
            resp = self.handle_rpc_message(msg)
            if resp is not None:
                out_stream.write(json.dumps(resp) + "\n")
                out_stream.flush()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Whole Body Compute Local Agents MCP App server")
    parser.add_argument("--runs-log", default=None, help="Optional local_agent_runs.jsonl path")
    parser.add_argument("--shadow-log", default=None, help="Optional specialist_router_shadow.jsonl path")
    parser.add_argument("--ledger", default=None, help="Optional router_telemetry_ledger.json path")
    parser.add_argument("--html", default=None, help="Optional UI HTML bundle override")
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        cwd_posix = Path.cwd().resolve().as_posix()
        if "/.gemini/config/plugins/" in cwd_posix:
            safe_dir = Path.home() / ".whole_body_compute"
            safe_dir.mkdir(parents=True, exist_ok=True)
            os.chdir(safe_dir)
    except OSError:
        pass
    server = LocalAgentsMCPServer(
        runs_log_path=args.runs_log,
        shadow_log_path=args.shadow_log,
        ledger_path=args.ledger,
        html_path=args.html,
    )
    server.run_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
