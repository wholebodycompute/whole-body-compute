"""
Pure-stdlib JSON-RPC 2.0 stdio MCP App server for Local Agents (`ui://wbc/local-agents.html`).

Implements SEP-1865 `ui://` resource serving and read-only visibility-split tools:
- `open_local_agents` (model + app): lightweight summary + Antigravity aux_pane/global entrypoints
- `local_scout` (model-visible, read-only): warm <30ms in-process AST/log scout & batch symbol slicer
- `app_list_local_runs` (`["app"]` only): merged, sanitized runs & promotion stats
- `app_get_daemon_vitals` (`["app"]` only): non-blocking local Metal/LiteRT/Thermal vitals
- `app_get_run_detail` (`["app"]` only): bounded, sanitized single-run inspection

Implementation is split across cohesive submodules in `whole_body_compute.mcp.local_agents_pro`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TextIO

from whole_body_compute import __version__
from whole_body_compute.core.env import wbc_path_env
from whole_body_compute.local.engine import resolve_litert_cache_dir
from whole_body_compute.local.run_events import _sanitize_text
from whole_body_compute.local.shadow_ledger import is_external_models_drive_mounted
from whole_body_compute.local.supervisor import ThermalSupervisor
from whole_body_compute.mcp.local_agents_pro.app_tools import AppToolsMixin
from whole_body_compute.mcp.local_agents_pro.constants import (
    _ALLOWED_ENV_TEMPLATE_NAMES,
    _BLOCKED_SYSTEM_PREFIXES,
    _SBFL_DANGEROUS_PYTEST_FLAGS,
    _SBFL_DISALLOWED_UV_FLAGS,
    _SBFL_INLINE_INTERP_FLAGS,
    _SBFL_SAFE_PYTEST_VALUE_FLAGS,
    _SBFL_SHELL_METACHARS,
    _SENSITIVE_CREDENTIAL_FILENAMES,
    _SENSITIVE_CREDENTIAL_SUFFIXES,
    DEFAULT_SCOUT_QUERY,
    DEFAULT_UI_HTML_PATH,
    HTTP_PROBE_TIMEOUT_S,
    MAX_APP_PAYLOAD_BYTES,
    MAX_INLINE_SLICE_CHARS,
    MAX_INLINE_SLICE_LINES,
    MAX_OPEN_PAYLOAD_BYTES,
    MAX_SCOUT_PAYLOAD_BYTES,
    RESOURCE_META,
    RESOURCE_MIME_TYPE,
    RESOURCE_URI,
    SCOUT_VALID_BUDGETS,
    SERVER_NAME,
    TOOLS,
    _default_http_probe,
    _extract_initialize_roots,
    _json_byte_size,
    _run_async,
)
from whole_body_compute.mcp.local_agents_pro.sbfl import ScoutSBFLMixin
from whole_body_compute.mcp.local_agents_pro.scout_tools import (
    ScoutToolsMixin,
    _get_warm_recon_scout,
)
from whole_body_compute.mcp.local_agents_pro.security import (
    _GROK_BUILD_SID_CACHE,
    _GROK_BUILD_SID_CACHE_TTL_S,
    ScoutSecurityMixin,
    _resolve_latest_grok_build_session_id,
    _resolve_mcp_shield_session,
)

__all__ = [
    "DEFAULT_SCOUT_QUERY",
    "DEFAULT_UI_HTML_PATH",
    "HTTP_PROBE_TIMEOUT_S",
    "MAX_APP_PAYLOAD_BYTES",
    "MAX_INLINE_SLICE_CHARS",
    "MAX_INLINE_SLICE_LINES",
    "MAX_OPEN_PAYLOAD_BYTES",
    "MAX_SCOUT_PAYLOAD_BYTES",
    "RESOURCE_META",
    "RESOURCE_MIME_TYPE",
    "RESOURCE_URI",
    "SCOUT_VALID_BUDGETS",
    "SERVER_NAME",
    "TOOLS",
    "_ALLOWED_ENV_TEMPLATE_NAMES",
    "_BLOCKED_SYSTEM_PREFIXES",
    "_GROK_BUILD_SID_CACHE",
    "_GROK_BUILD_SID_CACHE_TTL_S",
    "_SBFL_DANGEROUS_PYTEST_FLAGS",
    "_SBFL_DISALLOWED_UV_FLAGS",
    "_SBFL_INLINE_INTERP_FLAGS",
    "_SBFL_SAFE_PYTEST_VALUE_FLAGS",
    "_SBFL_SHELL_METACHARS",
    "_SENSITIVE_CREDENTIAL_FILENAMES",
    "_SENSITIVE_CREDENTIAL_SUFFIXES",
    "LocalAgentsMCPServer",
    "ThermalSupervisor",
    "_default_http_probe",
    "_extract_initialize_roots",
    "_get_warm_recon_scout",
    "_json_byte_size",
    "_resolve_latest_grok_build_session_id",
    "_resolve_mcp_shield_session",
    "_run_async",
    "is_external_models_drive_mounted",
    "main",
    "resolve_litert_cache_dir",
]


class LocalAgentsMCPServer(
    AppToolsMixin,
    ScoutToolsMixin,
    ScoutSBFLMixin,
    ScoutSecurityMixin,
):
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
