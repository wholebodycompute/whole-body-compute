"""App-visible and summary tool handlers for Local Agents MCP server."""

from __future__ import annotations

import datetime
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from whole_body_compute.local.run_events import (
    _sanitize_text,
    _sanitize_value,
    get_local_run_detail,
    list_merged_local_runs,
)
from whole_body_compute.mcp.local_agents_pro.constants import (
    HTTP_PROBE_TIMEOUT_S,
    MAX_APP_PAYLOAD_BYTES,
    MAX_OPEN_PAYLOAD_BYTES,
    _json_byte_size,
)


class AppToolsMixin:
    """Read-only `open_local_agents` and `app_*` tool handlers."""

    runs_log_path: Path | None
    shadow_log_path: Path | None
    ledger_path: Path | None
    _http_probe_fn: Callable[[str, float], dict[str, Any]]

    if TYPE_CHECKING:
        def _collect_hardware_vitals(self) -> dict[str, Any]: ...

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
            return {k: AppToolsMixin._trim_detail_strings(v, max_chars) for k, v in value.items()}
        if isinstance(value, list):
            return [AppToolsMixin._trim_detail_strings(v, max_chars) for v in value[:50]]
        return value
