"""
Pure-stdlib JSON-RPC 2.0 stdio MCP App server for Whole Body Compute Receipt (`ui://wbc/receipt.html`).

Implements SEP-1865 `ui://` resource serving and read-only visibility-split tools:
- `open_wbc_receipt` (model + app): lightweight summary + Antigravity aux_pane/global entrypoints
- `get_snapshot` (`["app"]` only): sanitized conversation telemetry, BBB receipt line items, and daily totals
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import hmac
import json
import math
import re
import sys
import threading
import time
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, TextIO

from whole_body_compute import __version__
from whole_body_compute.core.env import (
    wbc_env,
    wbc_int_env,
    wbc_is_testing,
    wbc_path_env,
)
from whole_body_compute.core.local_http import (
    LoopbackThreadingHTTPServer,
    close_http_server,
    extract_host_only,
    is_loopback_host,
)
from whole_body_compute.local.run_events import _sanitize_text, _sanitize_value
from whole_body_compute.organs.active_conversations import (
    get_active_conversations_telemetry,
)
from whole_body_compute.organs.immune_slicers import _get_audit_log_path
from whole_body_compute.organs.immune_stream import (
    _classify_stream_event,
    _format_stream_target,
)

SERVER_NAME = "whole-body-compute-receipt"
RESOURCE_URI = "ui://wbc/receipt.html"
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

MAX_OPEN_PAYLOAD_BYTES = 60 * 1024  # strictly < 60 KB
MAX_APP_PAYLOAD_BYTES = 120 * 1024  # strictly < 120 KB
MAX_CONTEXT_HOG_ITEMS = 5
DEFAULT_HTTP_HOST = "127.0.0.1"
DEFAULT_HTTP_PORT = 9485
HTTP_AUTH_TOKEN_ENV = "WBC_RECEIPT_HTTP_TOKEN"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_LOOPBACK_HOST_RE = re.compile(
    r"^(?:localhost|127\.0\.0\.1|\[::1\])(?::\d+)?$",
    re.IGNORECASE,
)
_LOOPBACK_ORIGIN_RE = re.compile(
    r"^https?://(?:localhost|127\.0\.0\.1|\[::1\])(?::\d+)?$",
    re.IGNORECASE,
)
MAX_HTTP_BODY_BYTES = 2 * 1024 * 1024
AUDIT_TAIL_BYTES = 1_048_576
MAX_CACHED_AUDIT_EVENTS = 10_000
USD_PER_MILLION_TOKENS = 3.0
SECONDS_PER_DAY = 86400.0
FINOPS_CACHE_TTL_SECONDS = 60.0
FINOPS_COLD_WAIT_SECONDS = 0.6

DEFAULT_UI_HTML_PATH = Path(__file__).parent / "ui" / "wbc_receipt.html"
DEFAULT_HERMES_RUN_DIR = Path.home() / ".whole_body_compute" / "run"

FALLBACK_UI_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>WBC Receipt</title>
  <style>
    body { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; margin: 16px; color: #111; background: #fafafa; }
    .card { border: 1px solid #ddd; border-radius: 8px; padding: 12px 16px; background: #fff; }
  </style>
</head>
<body>
  <div class="card">
    <h3>Whole Body Compute Receipt</h3>
    <p>Receipt UI bundle not built yet. Run the UI build or inspect tool structuredContent.</p>
  </div>
</body>
</html>
"""

TOOLS: list[dict[str, Any]] = [
    {
        "name": "open_wbc_receipt",
        "description": (
            "Open the Whole Body Compute Receipt pane and return BBB savings and context telemetry. "
            "Only call when the user explicitly asks to inspect savings, spend, or receipts — "
            "do NOT call during normal coding, debugging, or test tasks (returns a large telemetry snapshot)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "conversation_id": {
                    "type": "string",
                    "description": "Optional target conversation ID.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum receipt line items to include (1-100).",
                    "minimum": 1,
                    "maximum": 100,
                },
                "scope": {
                    "type": "string",
                    "enum": ["conversation", "all"],
                    "description": "Filter receipt line items to the selected conversation or show all.",
                },
            },
            "required": [],
        },
        "_meta": {
            "ui": {"resourceUri": RESOURCE_URI},
            "com.google.antigravity/ui": {
                "entrypoints": [
                    {"type": "aux_pane", "title": "WBC Receipt"},
                    {"type": "global", "title": "WBC Receipt"},
                ]
            },
        },
    },
    {
        "name": "get_snapshot",
        "description": "Fetch sanitized conversation telemetry, BBB receipt line items, and daily totals (app-only).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "conversation_id": {
                    "type": "string",
                    "description": "Optional target conversation ID.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum receipt line items to return (1-200).",
                    "minimum": 1,
                    "maximum": 200,
                    "default": 40,
                },
                "scope": {
                    "type": "string",
                    "enum": ["conversation", "all"],
                    "default": "conversation",
                    "description": "Filter line items to the selected conversation or show all recent items.",
                },
            },
            "required": [],
        },
        "_meta": {"ui": {"visibility": ["app"]}},
    },
    {
        "name": "export_receipt",
        "description": "Collect and scrub a sanitized diagnostic receipt (Markdown + summary) for clipboard sharing (app-only).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "anonymize_paths": {
                    "type": "boolean",
                    "default": True,
                    "description": "Hash private directory/repo segments (default: true).",
                },
                "days": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 90,
                    "default": 7,
                    "description": "Lookback window in days (1-90).",
                },
                "write_file": {
                    "type": "boolean",
                    "default": False,
                    "description": "Optionally also write a 0600 bundle under ~/.whole_body_compute/diagnostics/.",
                },
            },
            "required": [],
        },
        "_meta": {"ui": {"visibility": ["app"]}},
    },
    {
        "name": "send_receipt",
        "description": "Upload a sanitized diagnostic bundle to Whole Body Compute support and return a WBC-DIAG-XXXXXX receipt ID (app-only).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "anonymize_paths": {
                    "type": "boolean",
                    "default": True,
                    "description": "Hash private directory/repo segments (default: true).",
                },
                "days": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 90,
                    "default": 7,
                    "description": "Lookback window in days (1-90).",
                },
                "title": {
                    "type": "string",
                    "description": "Optional short diagnostic note.",
                },
            },
            "required": [],
        },
        "_meta": {"ui": {"visibility": ["app"]}},
    },
]


def _json_byte_size(obj: Any) -> int:
    return len(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _clamp_int(val: Any, default: int, lo: int, hi: int) -> int:
    try:
        parsed = int(val)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, parsed))


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        parsed = float(val)
        return parsed if math.isfinite(parsed) else default
    except (TypeError, ValueError):
        return default


def _resolve_hermes_run_dir(run_dir: str | Path | None = None) -> Path:
    if run_dir is not None:
        return Path(run_dir).expanduser()
    env_run = wbc_path_env("WBC_RUN_DIR")
    if env_run is not None:
        return env_run
    env_data = wbc_path_env("WBC_DATA_DIR")
    if env_data is not None:
        return env_data / "run"
    return DEFAULT_HERMES_RUN_DIR


def _load_hermes_fleet_receipt(run_dir: str | Path | None = None) -> dict[str, Any] | None:
    """Read `~/.whole_body_compute/run/hermes_snapshot.json` into a compact, zero-PII dict.

    Fail-open: returns ``None`` if the snapshot is missing, symlinked, unreadable, or malformed.
    """
    base_dir = _resolve_hermes_run_dir(run_dir)
    snapshot_path = base_dir / "hermes_snapshot.json"
    if snapshot_path.is_symlink() or not snapshot_path.is_file():
        return None

    try:
        raw = json.loads(snapshot_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None

    if not isinstance(raw, dict):
        return None

    fleet = raw.get("fleet")
    if not isinstance(fleet, dict):
        return None

    raw_profiles = raw.get("profiles")
    profiles_list = raw_profiles if isinstance(raw_profiles, list) else []

    compact_profiles: list[dict[str, Any]] = []
    for prof in profiles_list[:25]:
        if not isinstance(prof, dict):
            continue
        rc = prof.get("routing_config")
        primary_is_local = (
            bool(rc.get("primary_is_local"))
            if isinstance(rc, dict)
            else bool(prof.get("primary_is_local"))
        )
        compact_profiles.append(
            {
                "profile": _sanitize_text(str(prof.get("profile") or "").strip())[:64],
                "primary_is_local": primary_is_local,
                "local_success_rate_pct": round(_safe_float(prof.get("local_success_rate_pct")), 1),
                "cloud_fallback_rate_pct": round(_safe_float(prof.get("cloud_fallback_rate_pct")), 1),
                "cache_read_per_api_call": round(_safe_float(prof.get("cache_read_per_api_call")), 1),
                "cloud_cost_usd": round(max(0.0, _safe_float(prof.get("cloud_cost_usd"))), 4),
            }
        )

    lf_profiles = fleet.get("local_first_profiles")
    cf_profiles = fleet.get("cloud_first_profiles")
    local_first_count = (
        len(lf_profiles)
        if isinstance(lf_profiles, list)
        else sum(1 for p in compact_profiles if p["primary_is_local"])
    )
    cloud_first_count = (
        len(cf_profiles)
        if isinstance(cf_profiles, list)
        else sum(1 for p in compact_profiles if not p["primary_is_local"])
    )

    sa_raw = fleet.get("shield_attribution")
    sa = sa_raw if isinstance(sa_raw, dict) else {}

    def _sanitize_savings_range(raw_range: Any) -> dict[str, Any]:
        d = raw_range if isinstance(raw_range, dict) else {}
        bd_raw = d.get("breakdown")
        bd = bd_raw if isinstance(bd_raw, dict) else {}
        floor_usd = round(max(0.0, _safe_float(d.get("floor_usd"))), 4)
        realistic_usd = round(max(floor_usd, _safe_float(d.get("realistic_usd"))), 4)
        ceiling_usd = round(max(realistic_usd, _safe_float(d.get("ceiling_usd"))), 4)
        return {
            "floor_usd": floor_usd,
            "realistic_usd": realistic_usd,
            "ceiling_usd": ceiling_usd,
            "breakdown": {
                "direct_shield_usd": round(max(0.0, _safe_float(bd.get("direct_shield_usd"))), 4),
                "local_offload_usd": round(max(0.0, _safe_float(bd.get("local_offload_usd"))), 4),
                "local_scout_usd": round(max(0.0, _safe_float(bd.get("local_scout_usd"))), 4),
                "reingest_realistic_usd": round(
                    max(0.0, _safe_float(bd.get("reingest_realistic_usd"))), 4
                ),
            },
        }

    sl_raw = fleet.get("snowball_lift")
    sl = sl_raw if isinstance(sl_raw, dict) else {}
    sl_win_calls = max(0, _safe_int(sl.get("window_api_calls")))
    sl_conf = str(sl.get("confidence") or "").strip().lower()
    if sl_conf not in ("verified", "early_signal"):
        sl_conf = "verified" if sl_win_calls >= 100 else "early_signal"

    return {
        "observed_at_iso": _sanitize_text(str(raw.get("observed_at_iso") or "").strip())[:64],
        "profiles_discovered": max(
            0, _safe_int(fleet.get("profiles_discovered"), len(compact_profiles))
        ),
        "local_first_count": max(0, int(local_first_count)),
        "cloud_first_count": max(0, int(cloud_first_count)),
        "api_calls_total": max(0, _safe_int(fleet.get("api_calls_total"))),
        "local_call_pct": round(_safe_float(fleet.get("local_call_pct")), 1),
        "window_local_call_pct": round(_safe_float(fleet.get("window_local_call_pct")), 1),
        "local_first_fallback_rate_pct": round(
            _safe_float(fleet.get("local_first_fallback_rate_pct")), 1
        ),
        "cache_read_per_api_call": round(_safe_float(fleet.get("cache_read_per_api_call")), 1),
        "window_cache_read_per_api_call": round(
            _safe_float(fleet.get("window_cache_read_per_api_call")), 1
        ),
        "cloud_cost_usd": round(max(0.0, _safe_float(fleet.get("cloud_cost_usd"))), 4),
        "shield_attribution": {
            "local_scout_calls": max(0, _safe_int(sa.get("local_scout_calls"))),
            "shield_interventions": max(0, _safe_int(sa.get("shield_interventions"))),
            "shield_tokens_saved": max(0, _safe_int(sa.get("shield_tokens_saved"))),
            "window_shield_tokens_saved": max(0, _safe_int(sa.get("window_shield_tokens_saved"))),
            "estimated_cloud_quota_saved_usd": round(
                max(0.0, _safe_float(sa.get("estimated_cloud_quota_saved_usd"))), 4
            ),
            "savings_range": _sanitize_savings_range(sa.get("savings_range")),
            "window_savings_range": _sanitize_savings_range(sa.get("window_savings_range")),
        },
        "snowball_lift": {
            "baseline_cache_read_per_call": round(
                max(0.0, _safe_float(sl.get("baseline_cache_read_per_call"))), 1
            ),
            "current_window_cache_read_per_call": round(
                max(0.0, _safe_float(sl.get("current_window_cache_read_per_call"))), 1
            ),
            "cache_read_delta_pct": round(_safe_float(sl.get("cache_read_delta_pct")), 1),
            "window_api_calls": sl_win_calls,
            "confidence": sl_conf,
        },
        "profiles": compact_profiles,
    }


def _load_context_hogs(run_dir: str | Path | None = None) -> dict[str, Any] | None:
    """Extract a bounded ``context_hogs`` section (<= 5 items) + fleet health ratios.

    Sources data from ``~/.whole_body_compute/run/hermes_snapshot.json`` (local-only).
    ``cache_read_ratio`` and ``subagent_incomplete_rate`` are normalized floats in ``[0.0, 1.0]``;
    ``local_call_pct`` and ``local_token_pct`` are percentages in ``[0.0, 100.0]``.
    Fail-open: returns ``None`` if the snapshot is missing, symlinked, unreadable, or malformed.
    """
    base_dir = _resolve_hermes_run_dir(run_dir)
    snapshot_path = base_dir / "hermes_snapshot.json"
    if snapshot_path.is_symlink() or not snapshot_path.is_file():
        return None

    try:
        raw = json.loads(snapshot_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None

    if not isinstance(raw, dict):
        return None

    fleet = raw.get("fleet")
    if not isinstance(fleet, dict):
        return None

    raw_hogs: list[Any] = []
    if isinstance(fleet.get("top_context_hogs"), list) and fleet.get("top_context_hogs"):
        raw_hogs = list(fleet["top_context_hogs"])
    elif isinstance(raw.get("profiles"), list):
        for prof in raw["profiles"]:
            if isinstance(prof, dict) and isinstance(prof.get("top_context_hogs"), list):
                raw_hogs.extend(prof["top_context_hogs"])

    normalized: list[dict[str, Any]] = []
    for hog in raw_hogs:
        if not isinstance(hog, dict):
            continue
        raw_path = str(hog.get("path") or "").strip()
        raw_basename = str(hog.get("basename") or "").strip()
        if not raw_basename and raw_path:
            raw_basename = raw_path.replace("\\", "/").rsplit("/", 1)[-1]
        if not raw_basename:
            continue
        reads = max(0, _safe_int(hog.get("reads")))
        size_bytes = max(0, _safe_int(hog.get("size_bytes")))
        lines = max(0, _safe_int(hog.get("lines") or hog.get("estimated_lines")))
        if lines == 0 and size_bytes > 0:
            lines = max(1, size_bytes // 45)
        file_class = _sanitize_text(str(hog.get("file_class") or "other").strip())[:32] or "other"
        size_bucket = _sanitize_text(str(hog.get("size_bucket") or "<20KB").strip())[:24] or "<20KB"
        normalized.append(
            {
                "basename": _sanitize_text(raw_basename)[:96],
                "path": _sanitize_text(raw_path)[:240],
                "reads": reads,
                "lines": lines,
                "size_bytes": size_bytes,
                "file_class": file_class,
                "size_bucket": size_bucket,
            }
        )

    normalized.sort(
        key=lambda h: (h["reads"] * max(h["size_bytes"], h["lines"] * 45, 1), h["reads"]),
        reverse=True,
    )
    items = normalized[:MAX_CONTEXT_HOG_ITEMS]

    if fleet.get("cache_read_ratio") is not None:
        cache_read_ratio = max(0.0, min(1.0, _safe_float(fleet.get("cache_read_ratio"))))
    else:
        cache_read_tok = max(0.0, _safe_float(fleet.get("cache_read_tokens")))
        fresh_in_tok = max(0.0, _safe_float(fleet.get("fresh_input_tokens")))
        if fresh_in_tok > 0.0:
            denom = cache_read_tok + fresh_in_tok
        else:
            denom = (
                cache_read_tok
                + max(0.0, _safe_float(fleet.get("local_tokens")))
                + max(0.0, _safe_float(fleet.get("cloud_tokens")))
            )
        cache_read_ratio = (cache_read_tok / denom) if denom > 0.0 else 0.0
        cache_read_ratio = max(0.0, min(1.0, cache_read_ratio))

    subagent_incomplete_rate = max(
        0.0, min(1.0, _safe_float(fleet.get("subagent_incomplete_rate")))
    )
    local_call_pct = max(0.0, min(100.0, _safe_float(fleet.get("local_call_pct"))))

    if fleet.get("local_token_pct") is not None:
        local_token_pct = max(0.0, min(100.0, _safe_float(fleet.get("local_token_pct"))))
    else:
        loc_tok = max(0.0, _safe_float(fleet.get("local_tokens")))
        cld_tok = max(0.0, _safe_float(fleet.get("cloud_tokens")))
        tot_tok = loc_tok + cld_tok
        local_token_pct = (loc_tok / tot_tok * 100.0) if tot_tok > 0.0 else 0.0

    return {
        "items": items,
        "cache_read_ratio": round(cache_read_ratio, 4),
        "subagent_incomplete_rate": round(subagent_incomplete_rate, 4),
        "local_call_pct": round(local_call_pct, 1),
        "local_token_pct": round(local_token_pct, 1),
    }


def _default_finops_and_conditioning_summary() -> dict[str, Any]:
    return {
        "savings_range": {
            "floor_usd": 0.0,
            "realistic_usd": 0.0,
            "ceiling_usd": 0.0,
        },
        "conditioning": {
            "score": 0,
            "zone": "STRAINED",
            "clean_context_streak_days": 0,
            "clean_context_streak_threads": 0,
            "day0_lift_pct": 0.0,
            "has_unread_checkin": False,
            "checkin_title": "",
        },
        "dual_metric": {
            "api_equiv_usd": 0.0,
            "actual_billed_usd": 0.0,
            "quota_runway_mult": 1.0,
        },
        "headless_alerts": {
            "status": "pass",
            "alert_count": 0,
            "critical_count": 0,
            "warning_count": 0,
            "alerts": [],
            "metrics": {},
        },
        "trace_replay": _default_trace_replay_summary(),
    }


def _default_trace_replay_summary() -> dict[str, Any]:
    return {
        "window": "7d",
        "episodes_scanned": 0,
        "turns_scanned": 0,
        "actual_usd": 0.0,
        "recoverable_conservative_usd": 0.0,
        "recoverable_projected_usd": 0.0,
        "recoverable_pct": 0.0,
        "runtime_ms": 0.0,
        "by_lever": {},
        "top_leaky_threads": [],
    }


def _load_trace_replay_summary(window: str = "7d", top: int = 3) -> dict[str, Any]:
    """Run compact, fail-open $0.00 offline trace replay for Day-0 unshielded spend."""
    default_payload = _default_trace_replay_summary()
    try:
        from whole_body_compute.finops.trace_replay import run_offline_trace_replay

        rep = run_offline_trace_replay(window=window, top=top)
    except Exception:  # noqa: BLE001
        return default_payload
    if not isinstance(rep, dict):
        return default_payload
    safe_top: list[dict[str, Any]] = []
    for item in (rep.get("top_leaky_threads") or [])[:top]:
        if not isinstance(item, dict):
            continue
        safe_top.append(
            {
                "harness_id": _sanitize_text(str(item.get("harness_id") or ""))[:32],
                "title": _sanitize_text(str(item.get("title") or ""))[:60],
                "turns": max(0, _safe_int(item.get("turns"))),
                "actual_usd": round(max(0.0, _safe_float(item.get("actual_usd"))), 2),
                "recoverable_projected_usd": round(
                    max(0.0, _safe_float(item.get("recoverable_projected_usd"))), 2
                ),
                "dominant_lever": _sanitize_text(str(item.get("dominant_lever") or "none"))[:40],
            }
        )
    return {
        "window": _sanitize_text(str(rep.get("window") or window))[:16],
        "episodes_scanned": max(0, _safe_int(rep.get("episodes_scanned"))),
        "turns_scanned": max(0, _safe_int(rep.get("turns_scanned"))),
        "actual_usd": round(max(0.0, _safe_float(rep.get("actual_usd"))), 2),
        "recoverable_conservative_usd": round(
            max(0.0, _safe_float(rep.get("recoverable_conservative_usd"))), 2
        ),
        "recoverable_projected_usd": round(
            max(0.0, _safe_float(rep.get("recoverable_projected_usd"))), 2
        ),
        "recoverable_pct": round(max(0.0, _safe_float(rep.get("recoverable_pct"))), 1),
        "runtime_ms": round(max(0.0, _safe_float(rep.get("runtime_ms"))), 1),
        "by_lever": rep.get("by_lever") if isinstance(rep.get("by_lever"), dict) else {},
        "top_leaky_threads": safe_top,
    }


def _load_finops_and_conditioning_summary() -> dict[str, Any]:
    """Load 3-tier savings_range, conditioning, and dual_metric safely (Open-Core guarded)."""
    default_payload = _default_finops_and_conditioning_summary()
    try:
        from whole_body_compute.conditioning import (
            get_universal_finops_and_conditioning_bundle,
        )
    except Exception:  # noqa: BLE001
        return default_payload

    try:
        bundle = get_universal_finops_and_conditioning_bundle(
            window="30d",
            sync_providers=False,
            use_cache=True,
        )
    except Exception:  # noqa: BLE001
        return default_payload

    if not isinstance(bundle, dict):
        return default_payload

    spend = bundle.get("spend") if isinstance(bundle.get("spend"), dict) else {}
    raw_sr = spend.get("savings_range") if isinstance(spend.get("savings_range"), dict) else {}
    raw_dm = spend.get("dual_metric") if isinstance(spend.get("dual_metric"), dict) else {}
    raw_ha = spend.get("headless_alerts") if isinstance(spend.get("headless_alerts"), dict) else None
    if raw_ha is None:
        try:
            from whole_body_compute.finops.headless_alerts import (
                evaluate_headless_fleet_alerts,
            )

            raw_ha = evaluate_headless_fleet_alerts(spend)
        except Exception:  # noqa: BLE001
            raw_ha = {}
    sanitized_alerts: list[dict[str, Any]] = []
    for al in (raw_ha.get("alerts") or [])[:5]:
        if not isinstance(al, dict):
            continue
        sanitized_alerts.append(
            {
                "id": _sanitize_text(str(al.get("id") or ""))[:48],
                "severity": _sanitize_text(str(al.get("severity") or "warn")).lower() or "warn",
                "title": _sanitize_text(str(al.get("title") or ""))[:140],
                "summary": _sanitize_text(str(al.get("summary") or ""))[:220],
                "recommended_action": _sanitize_text(str(al.get("recommended_action") or ""))[:220],
            }
        )
    raw_ha_metrics = raw_ha.get("metrics") if isinstance(raw_ha.get("metrics"), dict) else {}
    headless_alerts_payload = {
        "status": _sanitize_text(str(raw_ha.get("status") or "pass")).lower() or "pass",
        "alert_count": max(0, _safe_int(raw_ha.get("alert_count"), len(sanitized_alerts))),
        "critical_count": max(0, _safe_int(raw_ha.get("critical_count"))),
        "warning_count": max(0, _safe_int(raw_ha.get("warning_count"))),
        "alerts": sanitized_alerts,
        "metrics": {
            "headless_runs": max(0, _safe_int(raw_ha_metrics.get("headless_runs"))),
            "flagship_headless_runs": max(0, _safe_int(raw_ha_metrics.get("flagship_headless_runs"))),
            "xhigh_reasoning_sessions": max(0, _safe_int(raw_ha_metrics.get("xhigh_reasoning_sessions"))),
            "zero_yield_runs": max(0, _safe_int(raw_ha_metrics.get("zero_yield_runs"))),
            "failed_retry_sessions": max(0, _safe_int(raw_ha_metrics.get("failed_retry_sessions"))),
        },
    }
    raw_cond = bundle.get("conditioning") if isinstance(bundle.get("conditioning"), dict) else {}
    raw_lift = bundle.get("day0_lift") if isinstance(bundle.get("day0_lift"), dict) else {}
    raw_ci = bundle.get("checkins") if isinstance(bundle.get("checkins"), dict) else {}
    raw_pulse = raw_ci.get("menu_bar_pulse") if isinstance(raw_ci.get("menu_bar_pulse"), dict) else {}
    latest_ci = raw_ci.get("latest_checkin") if isinstance(raw_ci.get("latest_checkin"), dict) else {}
    unacked = raw_ci.get("unacked_checkins") if isinstance(raw_ci.get("unacked_checkins"), list) else []

    has_unread = bool(raw_pulse.get("has_unread") or len(unacked) > 0)
    checkin_title = _sanitize_text(
        str(
            raw_pulse.get("menu_title")
            or latest_ci.get("title")
            or ("Weekly Check-In Ready" if has_unread else "")
        )
    )[:120]

    return {
        "savings_range": {
            "floor_usd": round(_safe_float(raw_sr.get("floor_usd")), 2),
            "realistic_usd": round(_safe_float(raw_sr.get("realistic_usd")), 2),
            "ceiling_usd": round(_safe_float(raw_sr.get("ceiling_usd")), 2),
        },
        "conditioning": {
            "score": max(0, min(100, _safe_int(raw_cond.get("score")))),
            "zone": _sanitize_text(str(raw_cond.get("zone") or "STRAINED")).upper() or "STRAINED",
            "clean_context_streak_days": max(0, _safe_int(raw_cond.get("clean_context_streak_days"))),
            "clean_context_streak_threads": max(0, _safe_int(raw_cond.get("clean_context_streak_threads"))),
            "day0_lift_pct": round(_safe_float(raw_lift.get("headline_lift_pct")), 1),
            "has_unread_checkin": has_unread,
            "checkin_title": checkin_title,
        },
        "dual_metric": {
            "api_equiv_usd": round(_safe_float(raw_dm.get("api_equiv_usd")), 2),
            "actual_billed_usd": round(_safe_float(raw_dm.get("actual_billed_usd")), 2),
            "quota_runway_mult": round(max(0.0, _safe_float(raw_dm.get("quota_runway_mult"), 1.0)), 2),
        },
        "headless_alerts": headless_alerts_payload,
        "trace_replay": _load_trace_replay_summary(window="7d", top=3)
        if not wbc_is_testing()
        else _default_trace_replay_summary(),
    }


DEFAULT_CONTEXT_WINDOW_TOKENS = 1_000_000


def _detect_focused_window_title() -> str:
    """Return the frontmost Antigravity window title on macOS, or empty string."""
    if sys.platform != "darwin":
        return ""
    try:
        import Quartz

        windows = Quartz.CGWindowListCopyWindowInfo(
            Quartz.kCGWindowListOptionOnScreenOnly,
            Quartz.kCGNullWindowID,
        )
        if not windows:
            return ""
        for win in windows:
            if win.get("kCGWindowOwnerName") == "Antigravity" and win.get("kCGWindowLayer") == 0:
                name = str(win.get("kCGWindowName") or "").strip()
                if name:
                    return name
    except (ImportError, OSError, RuntimeError, AttributeError, TypeError):
        return ""
    return ""


def _match_focused_conversation(
    conversations: Sequence[dict[str, Any]],
    window_title: str,
) -> dict[str, Any] | None:
    """Match an Antigravity window title against loaded conversations."""
    raw = str(window_title or "").strip()
    if not raw or not conversations:
        return None

    candidates: list[str] = []
    for part in (raw, raw.rsplit(" / ", 1)[-1] if " / " in raw else ""):
        cleaned = part.rstrip(".… ").strip()
        if cleaned and cleaned.lower() not in [c.lower() for c in candidates]:
            candidates.append(cleaned)

    if not candidates:
        return None

    # Pass 1: exact case-insensitive match on title, short_id, or conversation_id.
    for cand in candidates:
        cand_low = cand.lower()
        for conv in conversations:
            title_low = str(conv.get("title") or "").strip().lower()
            short_low = str(conv.get("short_id") or "").strip().lower()
            cid_low = str(conv.get("conversation_id") or "").strip().lower()
            if cand_low and cand_low in (title_low, short_low, cid_low):
                return conv

    # Pass 2: prefix match (handles Electron/macOS truncating long titles with '...').
    for cand in candidates:
        cand_low = cand.lower()
        if len(cand_low) < 6:
            continue
        for conv in conversations:
            title_low = str(conv.get("title") or "").strip().lower()
            if len(title_low) >= 6 and (
                title_low.startswith(cand_low) or cand_low.startswith(title_low)
            ):
                return conv

    return None


def _resolve_context_window_tokens() -> int:
    parsed = wbc_int_env("WBC_CONTEXT_WINDOW_TOKENS", 0)
    if parsed > 0:
        return parsed
    return DEFAULT_CONTEXT_WINDOW_TOKENS


def _compute_context_window_pct(live_tokens: int, window_tokens: int) -> float | None:
    if live_tokens <= 0 or window_tokens <= 0:
        return None
    return round((float(live_tokens) / float(window_tokens)) * 100.0, 1)


def _csi_to_zone(csi: float, health_tier: str | None = None) -> str:
    tier = str(health_tier or "").strip().upper()
    if tier == "RED" or csi >= 0.80:
        return "RED_TIGHT"
    if tier == "YELLOW" or csi >= 0.45:
        return "YELLOW_BALANCED"
    return "GREEN_ELASTIC"


def _estimate_usd(tokens_saved: int) -> float:
    return round((max(0, int(tokens_saved)) / 1_000_000.0) * USD_PER_MILLION_TOKENS, 4)


def _format_ts(ts_val: Any) -> str:
    try:
        ts_f = float(ts_val)
        return datetime.datetime.fromtimestamp(ts_f, tz=datetime.timezone.utc).isoformat()
    except (TypeError, ValueError, OSError):
        return ""


def _parse_audit_line_item(ev: dict[str, Any]) -> tuple[dict[str, Any], str, bool, float]:
    """Convert a raw BBB immune_audit.jsonl dict into a sanitized receipt line item."""
    raw_phase = str(ev.get("phase") or "pre").strip().lower()
    if raw_phase == "commit":
        phase = "CMIT"
    elif raw_phase == "flush":
        phase = "FLSH"
    else:
        phase = raw_phase.upper()[:4]
    decision = str(ev.get("decision") or ev.get("verdict") or ("post" if phase == "POST" else "allow")).lower()
    tool = _sanitize_text(str(ev.get("tool") or ev.get("tool_name") or ("stop" if phase == "STOP" else "tool")))[:40]
    raw_target = str(ev.get("target") or ev.get("file_path") or "")
    target = _sanitize_text(_format_stream_target(tool, raw_target, max_len=72))
    reason = _sanitize_text(str(ev.get("reason") or ""))[:140]

    saved_tokens = max(0, int(ev.get("direct_tokens_saved") or ev.get("saved_tokens") or 0))
    if saved_tokens > 0 and tool in ("read_file", "view_file", "Read", "NotebookRead"):
        raw_byte_ceil = int(ev.get("native_byte_ceiling") or 0)
        if raw_byte_ceil > 0:
            saved_tokens = min(saved_tokens, max(1, raw_byte_ceil // 4))
        elif tool in ("read_file", "view_file"):
            saved_tokens = min(saved_tokens, 11_520)
    raw_tokens = max(0, int(ev.get("raw_tokens") or ev.get("estimated_tokens") or 0))
    kept_tokens = max(0, int(ev.get("kept_tokens") or 0))
    if raw_tokens == 0 and (kept_tokens > 0 or saved_tokens > 0):
        raw_tokens = kept_tokens + saved_tokens
    elif kept_tokens == 0 and raw_tokens >= saved_tokens:
        kept_tokens = raw_tokens - saved_tokens

    kind, _, fallback_why, is_intervention = _classify_stream_event(
        ev,
        phase=phase,
        decision=decision,
        reason=reason,
        saved=saved_tokens,
    )
    if not reason:
        reason = fallback_why

    if kind in ("allow", "post") and saved_tokens > 0:
        reason_low = reason.lower()
        if (
            phase == "POST"
            or "slice" in reason_low
            or "context shield" in reason_low
            or "capped" in reason_low
            or "truncat" in reason_low
        ):
            kind = "slice"
        else:
            kind = "offload"

    verdict = kind.upper()

    ts_raw = ev.get("timestamp")
    try:
        ts_epoch = float(ts_raw) if ts_raw is not None else 0.0
    except (TypeError, ValueError):
        ts_epoch = 0.0

    conv_id = _sanitize_text(str(ev.get("conversation_id") or "").strip())[:80]
    item = {
        "ts": _format_ts(ts_epoch) if ts_epoch > 0 else _sanitize_text(str(ev.get("ts") or "")),
        "tool": tool,
        "verdict": verdict,
        "target": target,
        "raw_tokens": raw_tokens,
        "kept_tokens": kept_tokens,
        "saved_tokens": saved_tokens,
        "reason": reason,
        "conversation_id": conv_id,
    }
    return item, kind, is_intervention, ts_epoch


def _dedupe_rapid_savings_events(
    events: Sequence[tuple[dict[str, Any], str, bool, float]],
    *,
    window_s: float = 0.5,
) -> list[tuple[dict[str, Any], str, bool, float]]:
    """Drop rapid duplicate PreToolUse savings entries fired within window_s on rewritten args."""
    deduped: list[tuple[dict[str, Any], str, bool, float]] = []
    last_saved_ts: dict[tuple[str, str, str], float] = {}
    for entry in events:
        item, _kind, _is_intervention, ts_epoch = entry
        if item.get("saved_tokens", 0) > 0 and ts_epoch > 0.0:
            key = (
                str(item.get("conversation_id") or ""),
                str(item.get("tool") or ""),
                str(item.get("target") or ""),
            )
            prev_ts = last_saved_ts.get(key)
            if prev_ts is not None and 0.0 <= (ts_epoch - prev_ts) <= window_s:
                continue
            last_saved_ts[key] = ts_epoch
        deduped.append(entry)
    return deduped


class WBCReceiptMCPServer:
    """Stdio JSON-RPC 2.0 MCP App server for Whole Body Compute Receipt."""

    def __init__(
        self,
        *,
        audit_log_path: str | Path | None = None,
        brain_dir: str | Path | None = None,
        html_path: str | Path | None = None,
        hermes_run_dir: str | Path | None = None,
        now_ts: float | None = None,
        finops_cache_ttl: float | None = None,
        finops_wait_seconds: float = FINOPS_COLD_WAIT_SECONDS,
    ) -> None:
        self.audit_log_path = Path(audit_log_path) if audit_log_path is not None else None
        self.brain_dir = Path(brain_dir) if brain_dir is not None else None
        self.html_path = Path(html_path) if html_path is not None else DEFAULT_UI_HTML_PATH
        self.hermes_run_dir = Path(hermes_run_dir) if hermes_run_dir is not None else None
        self._now_ts_override = now_ts
        self._audit_cache_key: tuple[str, int, int, int] | None = None
        self._audit_cache_offset: int = 0
        self._audit_cache_events: list[tuple[dict[str, Any], str, bool, float]] = []
        self._last_focused_cid: str = ""
        self._rpc_lock = threading.Lock()
        if finops_cache_ttl is None:
            is_test_env = wbc_is_testing(include_pytest=True)
            self._finops_cache_ttl = 0.0 if is_test_env else FINOPS_CACHE_TTL_SECONDS
        else:
            self._finops_cache_ttl = max(0.0, float(finops_cache_ttl))
        self._finops_wait_seconds = max(0.0, float(finops_wait_seconds))
        self._finops_lock = threading.Lock()
        self._finops_cache: dict[str, Any] | None = None
        self._finops_cache_ts: float = 0.0
        self._finops_refresh_inflight: bool = False
        self._finops_done_event = threading.Event()

    def _trigger_finops_refresh(self) -> threading.Event:
        with self._finops_lock:
            if self._finops_refresh_inflight:
                return self._finops_done_event
            self._finops_refresh_inflight = True
            ev = threading.Event()
            self._finops_done_event = ev

        def _worker() -> None:
            try:
                summary = _load_finops_and_conditioning_summary()
            except Exception:  # noqa: BLE001
                summary = _default_finops_and_conditioning_summary()
            with self._finops_lock:
                self._finops_cache = summary
                self._finops_cache_ts = time.monotonic()
                self._finops_refresh_inflight = False
            ev.set()

        thread = threading.Thread(
            target=_worker,
            name="wbc-receipt-finops-refresh",
            daemon=True,
        )
        thread.start()
        return ev

    def _get_finops_and_conditioning_summary(self) -> dict[str, Any]:
        stale_cached: dict[str, Any] | None = None
        with self._finops_lock:
            if self._finops_cache is not None and self._finops_cache_ttl > 0.0:
                age = time.monotonic() - self._finops_cache_ts
                if age < self._finops_cache_ttl:
                    return self._finops_cache
                stale_cached = self._finops_cache

        if stale_cached is not None:
            self._trigger_finops_refresh()
            return stale_cached

        ev = self._trigger_finops_refresh()
        if self._finops_wait_seconds > 0.0:
            ev.wait(timeout=self._finops_wait_seconds)
        with self._finops_lock:
            if ev.is_set() and self._finops_cache is not None:
                return self._finops_cache
        return _default_finops_and_conditioning_summary()

    def _now_ts(self) -> float:
        return float(self._now_ts_override) if self._now_ts_override is not None else time.time()

    def get_tools(self) -> list[dict[str, Any]]:
        return TOOLS

    def get_resources(self) -> list[dict[str, Any]]:
        return [
            {
                "uri": RESOURCE_URI,
                "name": "WBC Receipt",
                "description": "Whole Body Compute BBB Receipt and context telemetry UI",
                "mimeType": RESOURCE_MIME_TYPE,
                "_meta": RESOURCE_META,
            }
        ]

    def read_resource(self, uri: str) -> dict[str, Any] | None:
        if uri != RESOURCE_URI:
            return None
        if self.html_path.is_file():
            try:
                html_text = self.html_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                html_text = FALLBACK_UI_HTML
        else:
            html_text = FALLBACK_UI_HTML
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

    def _load_conversations(self) -> list[dict[str, Any]]:
        try:
            telemetry = get_active_conversations_telemetry(
                brain_dir=self.brain_dir,
                include_flushed=True,
                sort_by="recent",
                now_ts=self._now_ts(),
                max_conversations=50,
            )
            raw_convs = telemetry.get("conversations") if isinstance(telemetry, dict) else []
        except Exception:  # noqa: BLE001
            raw_convs = []

        sanitized: list[dict[str, Any]] = []
        if not isinstance(raw_convs, list):
            return sanitized
        window_tokens = _resolve_context_window_tokens()
        for c in raw_convs[:50]:
            if not isinstance(c, dict):
                continue
            conv_id = _sanitize_text(str(c.get("conv_id") or c.get("conversation_id") or "").strip())
            if not conv_id:
                continue
            csi = round(float(c.get("csi") or 0.0), 3)
            health_tier = str(c.get("health_tier") or "GREEN").upper()
            full_size_kb = round(float(c.get("full_size_kb") or 0.0), 1)
            live_tokens = max(0, int(c.get("live_context_tokens") or 0))
            total_tokens_est = max(live_tokens, round((full_size_kb * 1024.0) / 4.0))
            sanitized.append(
                {
                    "conversation_id": conv_id,
                    "short_id": _sanitize_text(str(c.get("short_id") or conv_id[:8])),
                    "title": _sanitize_text(str(c.get("title") or conv_id[:8]))[:100],
                    "csi": csi,
                    "csi_zone": _csi_to_zone(csi, health_tier),
                    "health_tier": health_tier,
                    "live_context_tokens": live_tokens,
                    "context_window_tokens": window_tokens,
                    "context_window_pct": _compute_context_window_pct(live_tokens, window_tokens),
                    "total_tokens_est": total_tokens_est,
                    "transcript_kb": full_size_kb,
                    "steps": max(0, int(c.get("steps") or 0)),
                    "turns": max(0, int(c.get("turns") or 0)),
                    "planner_turns": max(0, int(c.get("planner_turns") or 0)),
                    "flushed": bool(c.get("flushed", False)),
                    "last_activity_ts": float(c.get("last_activity_ts") or 0.0),
                }
            )
        return sanitized

    def _load_audit_events(self) -> list[tuple[dict[str, Any], str, bool, float]]:
        log_path = _get_audit_log_path(self.audit_log_path)
        if not log_path.is_file():
            self._audit_cache_key = None
            self._audit_cache_offset = 0
            self._audit_cache_events = []
            return []

        try:
            st = log_path.stat()
        except OSError:
            self._audit_cache_key = None
            self._audit_cache_offset = 0
            self._audit_cache_events = []
            return []

        path_str = str(log_path)
        ino = st.st_ino
        mtime_ns = st.st_mtime_ns
        file_size = st.st_size
        cache_key = (path_str, ino, mtime_ns, file_size)

        if self._audit_cache_key == cache_key and self._audit_cache_offset == file_size:
            return list(self._audit_cache_events)

        def _parse_lines(raw_lines: list[str]) -> list[tuple[dict[str, Any], str, bool, float]]:
            parsed: list[tuple[dict[str, Any], str, bool, float]] = []
            for line in raw_lines:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    ev = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if not isinstance(ev, dict):
                    continue
                parsed.append(_parse_audit_line_item(ev))
            return parsed

        # Fast path: incremental append-only growth on the same file & inode.
        if self._audit_cache_key is not None:
            prev_path, prev_ino, _prev_mtime_ns, _prev_size = self._audit_cache_key
            prev_offset = self._audit_cache_offset
            if (
                prev_path == path_str
                and prev_ino == ino
                and file_size >= prev_offset
                and (file_size - prev_offset) < AUDIT_TAIL_BYTES
            ):
                try:
                    with log_path.open("rb") as fh:
                        fh.seek(prev_offset)
                        start_offset = fh.tell()
                        raw = fh.read()
                except OSError:
                    return list(self._audit_cache_events)
                last_nl = raw.rfind(b"\n")
                if last_nl != -1:
                    delta_lines = raw[:last_nl].decode("utf-8", errors="replace").splitlines()
                    if delta_lines:
                        self._audit_cache_events.extend(_parse_lines(delta_lines))
                        if len(self._audit_cache_events) > MAX_CACHED_AUDIT_EVENTS:
                            self._audit_cache_events = self._audit_cache_events[
                                -MAX_CACHED_AUDIT_EVENTS:
                            ]
                    self._audit_cache_offset = start_offset + last_nl + 1
                self._audit_cache_key = cache_key
                return list(self._audit_cache_events)

        # Full bounded tail read (first read, path/inode change, truncation, or large jump).
        try:
            with log_path.open("rb") as fh:
                if file_size > AUDIT_TAIL_BYTES:
                    fh.seek(file_size - AUDIT_TAIL_BYTES)
                    fh.readline()  # drop partial line
                start_offset = fh.tell()
                raw = fh.read()
        except OSError:
            return []

        last_nl = raw.rfind(b"\n")
        if last_nl == -1:
            events: list[tuple[dict[str, Any], str, bool, float]] = []
            consumed_offset = start_offset
        else:
            raw_lines = raw[:last_nl].decode("utf-8", errors="replace").splitlines()
            events = _parse_lines(raw_lines)
            consumed_offset = start_offset + last_nl + 1

        if len(events) > MAX_CACHED_AUDIT_EVENTS:
            events = events[-MAX_CACHED_AUDIT_EVENTS:]
        self._audit_cache_key = cache_key
        self._audit_cache_offset = consumed_offset
        self._audit_cache_events = events
        return list(self._audit_cache_events)

    def _build_snapshot(
        self,
        *,
        conversation_id: str | None = None,
        limit: int = 40,
        scope: str = "conversation",
    ) -> dict[str, Any]:
        conversations = self._load_conversations()
        parsed_events = _dedupe_rapid_savings_events(self._load_audit_events())
        now_ts = self._now_ts()
        day_cutoff = now_ts - SECONDS_PER_DAY

        # Aggregate daily totals and per-conversation savings/interceptions.
        daily_total_events = 0
        daily_interceptions = 0
        daily_blocks = 0
        daily_slices = 0
        daily_heals = 0
        daily_commits = 0
        daily_flushes = 0
        daily_tokens_saved = 0

        conv_saved: dict[str, int] = {}
        conv_interceptions: dict[str, int] = {}

        for item, kind, is_intervention, ts_epoch in parsed_events:
            cid = item["conversation_id"]
            if cid:
                conv_saved[cid] = conv_saved.get(cid, 0) + item["saved_tokens"]
                if is_intervention:
                    conv_interceptions[cid] = conv_interceptions.get(cid, 0) + 1

            if ts_epoch == 0.0 or ts_epoch >= day_cutoff:
                daily_total_events += 1
                daily_tokens_saved += item["saved_tokens"]
                if is_intervention:
                    daily_interceptions += 1
                if kind == "block":
                    daily_blocks += 1
                elif kind == "slice":
                    daily_slices += 1
                elif kind == "heal":
                    daily_heals += 1
                elif kind == "commit":
                    daily_commits += 1
                elif kind == "flush":
                    daily_flushes += 1

        req_cid = str(conversation_id or "").strip()
        selected_conv: dict[str, Any] | None = None
        if req_cid:
            for c in conversations:
                if c["conversation_id"] == req_cid or c["short_id"] == req_cid:
                    selected_conv = c
                    break
        elif conversations:
            focused_title = _detect_focused_window_title()
            selected_conv = _match_focused_conversation(conversations, focused_title)
            if selected_conv is not None:
                self._last_focused_cid = selected_conv["conversation_id"]
            elif self._last_focused_cid:
                for c in conversations:
                    if c["conversation_id"] == self._last_focused_cid:
                        selected_conv = c
                        break

        if selected_conv is not None:
            sel_cid = selected_conv["conversation_id"]
            sel_saved = conv_saved.get(sel_cid, 0)
            sel_interceptions = conv_interceptions.get(sel_cid, 0)
            selected: dict[str, Any] = {
                "conversation_id": sel_cid,
                "title": selected_conv["title"],
                "live_context_tokens": selected_conv["live_context_tokens"],
                "context_window_tokens": selected_conv["context_window_tokens"],
                "context_window_pct": selected_conv["context_window_pct"],
                "total_tokens_est": selected_conv["total_tokens_est"],
                "csi": selected_conv["csi"],
                "csi_zone": selected_conv["csi_zone"],
                "transcript_kb": selected_conv["transcript_kb"],
                "steps": max(0, int(selected_conv.get("steps") or 0)),
                "turns": max(0, int(selected_conv.get("turns") or 0)),
                "planner_turns": max(0, int(selected_conv.get("planner_turns") or 0)),
                "tokens_saved": sel_saved,
                "est_usd_saved": _estimate_usd(sel_saved),
                "interceptions_count": sel_interceptions,
            }
        else:
            sel_cid = req_cid
            sel_saved = conv_saved.get(sel_cid, 0) if sel_cid else daily_tokens_saved
            sel_interceptions = conv_interceptions.get(sel_cid, 0) if sel_cid else daily_interceptions
            selected = {
                "conversation_id": sel_cid,
                "title": sel_cid[:8] if sel_cid else "No Focused Chat",
                "live_context_tokens": 0,
                "context_window_tokens": _resolve_context_window_tokens(),
                "context_window_pct": None,
                "total_tokens_est": 0,
                "csi": 0.0,
                "csi_zone": "GREEN_ELASTIC",
                "transcript_kb": 0.0,
                "steps": 0,
                "turns": 0,
                "planner_turns": 0,
                "tokens_saved": sel_saved,
                "est_usd_saved": _estimate_usd(sel_saved),
                "interceptions_count": sel_interceptions,
            }

        # Filter line items (most recent first).
        recent_items = [item for item, _, _, _ in reversed(parsed_events)]
        norm_scope = "all" if str(scope or "").strip().lower() == "all" else "conversation"
        scope_fallback = False

        if norm_scope == "conversation" and selected["conversation_id"]:
            matched = [it for it in recent_items if it["conversation_id"] == selected["conversation_id"]]
            if matched:
                line_items = matched[:limit]
            else:
                line_items = recent_items[:limit]
                scope_fallback = bool(recent_items)
        else:
            line_items = recent_items[:limit]

        daily_totals = {
            "total_events": daily_total_events,
            "interceptions_count": daily_interceptions,
            "blocks_count": daily_blocks,
            "slices_count": daily_slices,
            "heals_count": daily_heals,
            "commits_count": daily_commits,
            "flushes_count": daily_flushes,
            "tokens_saved": daily_tokens_saved,
            "est_usd_saved": _estimate_usd(daily_tokens_saved),
        }

        hermes_fleet = _load_hermes_fleet_receipt(self.hermes_run_dir)
        context_hogs = _load_context_hogs(self.hermes_run_dir)
        finops_summary = self._get_finops_and_conditioning_summary()

        return _sanitize_value(
            {
                "scope": norm_scope,
                "scope_fallback": scope_fallback,
                "conversations": conversations,
                "selected": selected,
                "line_items": line_items,
                "daily_totals": daily_totals,
                "hermes_fleet": hermes_fleet,
                "context_hogs": context_hogs,
                "savings_range": finops_summary["savings_range"],
                "conditioning": finops_summary["conditioning"],
                "dual_metric": finops_summary["dual_metric"],
                "headless_alerts": finops_summary.get("headless_alerts")
                or _default_finops_and_conditioning_summary()["headless_alerts"],
                "trace_replay": finops_summary.get("trace_replay")
                or _default_trace_replay_summary(),
            }
        )

    @staticmethod
    def _enforce_payload_budget(result: dict[str, Any], max_bytes: int) -> dict[str, Any]:
        if _json_byte_size(result) < max_bytes:
            return result
        sc = result.get("structuredContent")
        if not isinstance(sc, dict):
            return result
        items = list(sc.get("line_items") or [])
        while items and _json_byte_size(result) >= max_bytes:
            items = items[: max(0, len(items) // 2)]
            sc["line_items"] = items
        convs = list(sc.get("conversations") or [])
        while convs and _json_byte_size(result) >= max_bytes:
            convs = convs[: max(0, len(convs) // 2)]
            sc["conversations"] = convs
        hf = sc.get("hermes_fleet")
        if isinstance(hf, dict):
            profs = list(hf.get("profiles") or [])
            while profs and _json_byte_size(result) >= max_bytes:
                profs = profs[: max(0, len(profs) // 2)]
                hf["profiles"] = profs
        ch = sc.get("context_hogs")
        if isinstance(ch, dict):
            hog_items = list(ch.get("items") or [])
            while hog_items and _json_byte_size(result) >= max_bytes:
                hog_items = hog_items[: max(0, len(hog_items) // 2)]
                ch["items"] = hog_items
        if _json_byte_size(result) >= max_bytes and sc.get("hermes_fleet") is not None:
            sc["hermes_fleet"] = None
        if _json_byte_size(result) >= max_bytes and sc.get("context_hogs") is not None:
            sc["context_hogs"] = None
        ha_sc = sc.get("headless_alerts")
        if isinstance(ha_sc, dict) and _json_byte_size(result) >= max_bytes:
            ha_sc["alerts"] = list(ha_sc.get("alerts") or [])[:1]
        if _json_byte_size(result) >= max_bytes:
            content = result.get("content")
            if isinstance(content, list) and content and isinstance(content[0], dict):
                txt = str(content[0].get("text") or "")
                while len(txt) > 64 and _json_byte_size(result) >= max_bytes:
                    txt = txt[: max(64, len(txt) // 2)]
                    content[0]["text"] = txt
        return result

    def _tool_open_wbc_receipt(self, args: dict[str, Any]) -> dict[str, Any]:
        conv_id = str(args.get("conversation_id") or "").strip() or None
        limit = _clamp_int(args.get("limit"), default=20, lo=1, hi=100)
        scope = str(args.get("scope") or "conversation").strip().lower()
        if scope not in ("conversation", "all"):
            scope = "conversation"
        snapshot = self._build_snapshot(conversation_id=conv_id, limit=limit, scope=scope)
        sel = snapshot["selected"]
        dt = snapshot["daily_totals"]
        win_pct = sel.get("context_window_pct")
        win_part = f" | Window {win_pct:.1f}%" if isinstance(win_pct, (int, float)) else ""
        summary_text = (
            f"WBC Receipt | {sel['title']} | CSI {sel['csi']:.2f} ({sel['csi_zone']}){win_part} | "
            f"Saved {sel['tokens_saved']:,} tok (~${sel['est_usd_saved']:.2f}) | "
            f"24h BBB: {dt['interceptions_count']} interceptions, {dt['tokens_saved']:,} tok saved (~${dt['est_usd_saved']:.2f})"
        )
        hf = snapshot.get("hermes_fleet")
        if isinstance(hf, dict):
            sa = hf.get("shield_attribution") or {}
            sr = sa.get("savings_range") if isinstance(sa.get("savings_range"), dict) else {}
            sl = hf.get("snowball_lift") if isinstance(hf.get("snowball_lift"), dict) else {}
            range_part = ""
            if float(sr.get("ceiling_usd") or 0.0) > 0.0:
                range_part = (
                    f" | Range Realistic ${float(sr.get('realistic_usd', 0.0)):.2f} "
                    f"[Floor ${float(sr.get('floor_usd', 0.0)):.2f} - Ceiling ${float(sr.get('ceiling_usd', 0.0)):.2f}]"
                )
            lift_part = ""
            if (
                int(sl.get("window_api_calls") or 0) > 0
                or float(sl.get("baseline_cache_read_per_call") or 0.0) > 0.0
            ):
                conf_lbl = "verified" if sl.get("confidence") == "verified" else "early signal"
                lift_part = (
                    f" | Lift {float(sl.get('cache_read_delta_pct', 0.0)):+.1f}% "
                    f"(N={int(sl.get('window_api_calls', 0))}, {conf_lbl})"
                )
            summary_text += (
                f"\nHermes Fleet ({hf['profiles_discovered']} profiles) | "
                f"Local {hf['local_call_pct']:.1f}% | "
                f"Fallback {hf['local_first_fallback_rate_pct']:.1f}% | "
                f"Snowball {hf['cache_read_per_api_call']:,.1f} cr/call | "
                f"Shield saved ~${sa.get('estimated_cloud_quota_saved_usd', 0.0):.2f} "
                f"({sa.get('local_scout_calls', 0)} scout calls)"
                f"{range_part}{lift_part}"
            )
        sr = snapshot.get("savings_range") or {}
        cond = snapshot.get("conditioning") or {}
        dm = snapshot.get("dual_metric") or {}
        ha = snapshot.get("headless_alerts") or {}
        if (
            float(sr.get("ceiling_usd") or 0.0) > 0.0
            or float(sr.get("realistic_usd") or 0.0) > 0.0
            or int(cond.get("score") or 0) > 0
            or bool(cond.get("has_unread_checkin"))
        ):
            summary_text += (
                f"\n30d FinOps: ${float(sr.get('realistic_usd', 0.0)):.2f} realistic saved "
                f"(${float(sr.get('floor_usd', 0.0)):.2f}-${float(sr.get('ceiling_usd', 0.0)):.2f}) | "
                f"Equiv ${float(dm.get('api_equiv_usd', 0.0)):.2f} / Cash ${float(dm.get('actual_billed_usd', 0.0)):.2f} "
                f"({float(dm.get('quota_runway_mult', 1.0)):.2f}x runway) | "
                f"Conditioning {int(cond.get('score', 0))}/100 ({cond.get('zone', 'STRAINED')}, "
                f"{int(cond.get('clean_context_streak_days', 0))}d streak, "
                f"{float(cond.get('day0_lift_pct', 0.0)):+.1f}% vs Day 0)"
            )
        ha_alerts = ha.get("alerts") if isinstance(ha, dict) else None
        if isinstance(ha_alerts, list) and ha_alerts:
            alert_parts = [
                f"[{str(a.get('severity') or 'warn').upper()}] {a.get('title') or a.get('id') or ''!s}"
                for a in ha_alerts[:3]
            ]
            summary_text += f"\nFinOps Alerts ({len(ha_alerts)}): " + " | ".join(alert_parts)
        tr = snapshot.get("trace_replay") or {}
        if (
            isinstance(tr, dict)
            and int(tr.get("episodes_scanned") or 0) > 0
            and float(tr.get("recoverable_projected_usd") or 0.0) > 0.0
        ):
            summary_text += (
                f"\n{tr.get('window', '7d')} Offline Replay: "
                f"${float(tr.get('recoverable_projected_usd', 0.0)):.2f} recoverable "
                f"({float(tr.get('recoverable_pct', 0.0)):.1f}% across "
                f"{int(tr.get('episodes_scanned', 0))} threads, "
                f"${float(tr.get('actual_usd', 0.0)):.2f} unshielded)"
            )
        result = {
            "content": [{"type": "text", "text": summary_text}],
            "structuredContent": snapshot,
        }
        return self._enforce_payload_budget(result, MAX_OPEN_PAYLOAD_BYTES)

    def _tool_app_get_receipt_snapshot(self, args: dict[str, Any]) -> dict[str, Any]:
        conv_id = str(args.get("conversation_id") or "").strip() or None
        limit = _clamp_int(args.get("limit"), default=40, lo=1, hi=200)
        scope = str(args.get("scope") or "conversation").strip().lower()
        if scope not in ("conversation", "all"):
            scope = "conversation"
        snapshot = self._build_snapshot(conversation_id=conv_id, limit=limit, scope=scope)
        result = {
            "content": [
                {
                    "type": "text",
                    "text": f"Loaded {len(snapshot['line_items'])} receipt line items ({snapshot['scope']}).",
                }
            ],
            "structuredContent": snapshot,
        }
        return self._enforce_payload_budget(result, MAX_APP_PAYLOAD_BYTES)

    def _tool_app_export_diagnostic_receipt(self, args: dict[str, Any]) -> dict[str, Any]:
        from whole_body_compute.support_bundle import (
            _build_bundle_summary,
            collect_support_bundle,
            export_doctor_diagnostics,
            format_support_bundle_markdown,
        )

        anonymize_paths = bool(args.get("anonymize_paths", True))
        days = _clamp_int(args.get("days"), default=7, lo=1, hi=90)
        write_file = bool(args.get("write_file", False))
        collect_kwargs: dict[str, Any] = {
            "days": days,
            "anonymize_paths": anonymize_paths,
            "include_organ_vitals": True,
            "now_ts": self._now_ts(),
        }
        if self.hermes_run_dir is not None:
            collect_kwargs["run_dir"] = self.hermes_run_dir

        if write_file:
            exp_res = export_doctor_diagnostics(**collect_kwargs)
            bundle = exp_res["bundle"]
            json_path = exp_res.get("json_path")
            md_path = exp_res.get("markdown_path")
        else:
            bundle = collect_support_bundle(**collect_kwargs)
            json_path = None
            md_path = None

        markdown = format_support_bundle_markdown(bundle, anonymize_paths=anonymize_paths)
        summary = _build_bundle_summary(
            bundle,
            days=days,
            anonymize_paths=anonymize_paths,
        )
        max_md_chars = MAX_APP_PAYLOAD_BYTES - 16 * 1024
        if len(markdown.encode("utf-8")) > max_md_chars:
            markdown = markdown.encode("utf-8")[:max_md_chars].decode("utf-8", errors="ignore") + "\n...[truncated]\n"

        structured: dict[str, Any] = {
            "ok": True,
            "window_days": days,
            "anonymize_paths": anonymize_paths,
            "markdown": markdown,
            "summary": summary,
        }
        if json_path:
            structured["json_path"] = json_path
        if md_path:
            structured["markdown_path"] = md_path

        result = {
            "content": [
                {
                    "type": "text",
                    "text": f"Prepared sanitized diagnostic receipt ({days}d, anonymize_paths={anonymize_paths}).",
                }
            ],
            "structuredContent": _sanitize_value(structured),
        }
        return self._enforce_payload_budget(result, MAX_APP_PAYLOAD_BYTES)

    def _tool_app_send_diagnostic_receipt(self, args: dict[str, Any]) -> dict[str, Any]:
        from whole_body_compute.support_bundle import submit_support_feedback

        anonymize_paths = bool(args.get("anonymize_paths", True))
        days = _clamp_int(args.get("days"), default=7, lo=1, hi=90)
        title = _sanitize_text(str(args.get("title") or "").strip())[:160]
        send_kwargs: dict[str, Any] = {
            "category": "diagnostics",
            "title": title,
            "anonymize_paths": anonymize_paths,
            "days": days,
            "include_organ_vitals": True,
            "now_ts": self._now_ts(),
        }
        if self.hermes_run_dir is not None:
            send_kwargs["run_dir"] = self.hermes_run_dir

        res = submit_support_feedback(**send_kwargs)
        if not res.get("ok"):
            err_msg = _sanitize_text(str(res.get("error") or "Diagnostic upload failed."))
            return {
                "isError": True,
                "content": [{"type": "text", "text": err_msg}],
                "structuredContent": _sanitize_value(res),
            }

        receipt_id = str(res.get("receipt_id") or "")
        result = {
            "content": [
                {
                    "type": "text",
                    "text": f"Sent sanitized diagnostic receipt: {receipt_id}",
                }
            ],
            "structuredContent": _sanitize_value(
                {
                    "ok": True,
                    "receipt_id": receipt_id,
                    "status_code": res.get("status_code", 200),
                    "anonymize_paths": anonymize_paths,
                    "window_days": days,
                }
            ),
        }
        return self._enforce_payload_budget(result, MAX_APP_PAYLOAD_BYTES)

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = arguments if isinstance(arguments, dict) else {}
        if name == "open_wbc_receipt":
            return self._tool_open_wbc_receipt(args)
        if name == "get_snapshot":
            return self._tool_app_get_receipt_snapshot(args)
        if name == "export_receipt":
            return self._tool_app_export_diagnostic_receipt(args)
        if name == "send_receipt":
            return self._tool_app_send_diagnostic_receipt(args)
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
        if stdin is None and self._finops_cache_ttl > 0.0:
            self._trigger_finops_refresh()
        for line in in_stream:
            raw = line.strip()
            if not raw:
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                try:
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
                except BrokenPipeError:
                    return
                continue
            try:
                resp = self.handle_rpc_message(msg)
                payload = json.dumps(resp) if resp is not None else None
            except Exception as exc:  # noqa: BLE001
                safe_err = _sanitize_text(f"{type(exc).__name__}: {exc}")[:240]
                with contextlib.suppress(Exception):
                    sys.stderr.write(f"[wbc_receipt_server] RPC error: {safe_err}\n")
                    sys.stderr.flush()
                msg_id = msg.get("id") if isinstance(msg, dict) else None
                if msg_id is None:
                    payload = None
                else:
                    payload = json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": msg_id,
                            "error": {"code": -32603, "message": f"Internal error: {safe_err}"},
                        }
                    )
            if payload is not None:
                try:
                    out_stream.write(payload + "\n")
                    out_stream.flush()
                except BrokenPipeError:
                    return

    def run_http(
        self,
        *,
        host: str = DEFAULT_HTTP_HOST,
        port: int = DEFAULT_HTTP_PORT,
        auth_token: str | None = None,
    ) -> None:
        httpd = create_http_server(self, host=host, port=port, auth_token=auth_token)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            close_http_server(httpd)


def _is_loopback_host(host: str) -> bool:
    raw = host.strip()
    if not raw:
        return False
    if raw.startswith("[") and raw.endswith("]"):
        return is_loopback_host(raw[1:-1])
    if ":" in raw and raw.lower() != "::1":
        return False
    return is_loopback_host(raw)


def _is_allowed_host_header(host_header: str | None) -> bool:
    if not host_header:
        return False
    raw = host_header.strip()
    if not _LOOPBACK_HOST_RE.match(raw):
        return False
    return is_loopback_host(extract_host_only(raw))


def _validate_origin_header(origin_header: str | None) -> tuple[bool, str | None]:
    if origin_header is None:
        return True, None
    cleaned = origin_header.strip()
    if not cleaned or not _LOOPBACK_ORIGIN_RE.match(cleaned):
        return False, None
    return True, cleaned


class _WBCReceiptThreadingHTTPServer(LoopbackThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    mcp_server: WBCReceiptMCPServer
    auth_token: str | None = None


class WBCReceiptHTTPRequestHandler(BaseHTTPRequestHandler):
    """Pure-stdlib Streamable HTTP MCP handler (`/mcp` + `/health`)."""

    server: _WBCReceiptThreadingHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_cors_headers(self, allowed_origin: str | None = None) -> None:
        if allowed_origin:
            self.send_header("Access-Control-Allow-Origin", allowed_origin)
            self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header(
            "Access-Control-Allow-Headers",
            "Content-Type, Accept, Mcp-Session-Id, Authorization",
        )

    def _send_json(
        self,
        status: int,
        payload: dict[str, Any],
        *,
        allowed_origin: str | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers(allowed_origin=allowed_origin)
        if extra_headers:
            for key, value in extra_headers.items():
                self.send_header(key, value)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _check_auth(self) -> bool:
        expected = self.server.auth_token
        if not expected:
            return True
        auth_header = self.headers.get("Authorization") or ""
        scheme, sep, provided = auth_header.partition(" ")
        if not sep or scheme.lower() != "bearer" or not provided:
            return False
        return hmac.compare_digest(provided, expected)

    def _validate_request(self, *, require_auth: bool) -> tuple[bool, str | None]:
        if not _is_allowed_host_header(self.headers.get("Host")):
            self._send_json(403, {"error": "forbidden_host"})
            return False, None

        origin_ok, allowed_origin = _validate_origin_header(self.headers.get("Origin"))
        if not origin_ok:
            self._send_json(403, {"error": "forbidden_origin"})
            return False, None

        if require_auth and not self._check_auth():
            self._send_json(
                401,
                {"error": "unauthorized"},
                allowed_origin=allowed_origin,
                extra_headers={"WWW-Authenticate": "Bearer"},
            )
            return False, None

        return True, allowed_origin

    def do_OPTIONS(self) -> None:
        ok, allowed_origin = self._validate_request(require_auth=False)
        if not ok:
            return
        self.send_response(204)
        self._send_cors_headers(allowed_origin=allowed_origin)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        ok, allowed_origin = self._validate_request(require_auth=True)
        if not ok:
            return
        path = self.path.split("?", 1)[0]
        if path in ("/health", "/health/"):
            self._send_json(
                200,
                {
                    "status": "ok",
                    "server": SERVER_NAME,
                    "version": __version__,
                    "transport": "streamable-http",
                },
                allowed_origin=allowed_origin,
            )
            return
        self._send_json(404, {"error": "not_found"}, allowed_origin=allowed_origin)

    def do_POST(self) -> None:
        ok, allowed_origin = self._validate_request(require_auth=True)
        if not ok:
            return
        path = self.path.split("?", 1)[0]
        if path not in ("/mcp", "/mcp/"):
            self._send_json(404, {"error": "not_found"}, allowed_origin=allowed_origin)
            return

        raw_len = self.headers.get("Content-Length")
        try:
            content_length = int(raw_len) if raw_len is not None else 0
        except ValueError:
            self._send_json(
                400,
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": "Invalid Content-Length"},
                },
                allowed_origin=allowed_origin,
            )
            return

        if content_length < 0 or content_length > MAX_HTTP_BODY_BYTES:
            self._send_json(
                413,
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32600, "message": "Request entity too large"},
                },
                allowed_origin=allowed_origin,
            )
            return

        raw_body = self.rfile.read(content_length) if content_length > 0 else b""
        try:
            msg = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(
                400,
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": "Parse error"},
                },
                allowed_origin=allowed_origin,
            )
            return

        with self.server.mcp_server._rpc_lock:
            resp = self.server.mcp_server.handle_rpc_message(msg)

        if resp is None:
            self.send_response(202)
            self._send_cors_headers(allowed_origin=allowed_origin)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        self._send_json(200, resp, allowed_origin=allowed_origin)


def create_http_server(
    mcp_server: WBCReceiptMCPServer,
    *,
    host: str = DEFAULT_HTTP_HOST,
    port: int = DEFAULT_HTTP_PORT,
    auth_token: str | None = None,
) -> ThreadingHTTPServer:
    """Create a Streamable HTTP ``ThreadingHTTPServer`` bound to ``(host, port)``."""
    effective_token = (
        auth_token if auth_token is not None else wbc_env(HTTP_AUTH_TOKEN_ENV)
    )
    if effective_token is not None:
        effective_token = effective_token.strip() or None
    if not _is_loopback_host(host) and not effective_token:
        raise ValueError(
            f"Refusing to bind non-loopback host {host!r} without an auth token. "
            f"Pass --auth-token or set {HTTP_AUTH_TOKEN_ENV}."
        )
    httpd = _WBCReceiptThreadingHTTPServer(
        (host, port),
        WBCReceiptHTTPRequestHandler,
        allow_non_loopback=not _is_loopback_host(host),
    )
    httpd.mcp_server = mcp_server
    httpd.auth_token = effective_token
    return httpd


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Whole Body Compute Receipt MCP App server")
    parser.add_argument("--audit-log", default=None, help="Optional immune_audit.jsonl path")
    parser.add_argument("--brain-dir", default=None, help="Optional Antigravity brain directory")
    parser.add_argument("--html", default=None, help="Optional UI HTML bundle override")
    parser.add_argument("--hermes-run-dir", default=None, help="Optional Hermes run directory override")
    parser.add_argument(
        "--http",
        action="store_true",
        help="Run Streamable HTTP transport (/mcp + /health) instead of stdio",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HTTP_HOST,
        help=f"HTTP bind host when --http is set (default: {DEFAULT_HTTP_HOST})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_HTTP_PORT,
        help=f"HTTP bind port when --http is set (default: {DEFAULT_HTTP_PORT})",
    )
    parser.add_argument(
        "--auth-token",
        default=None,
        help=(
            f"Bearer auth token for HTTP transport (or set {HTTP_AUTH_TOKEN_ENV}). "
            "Required when binding a non-loopback --host."
        ),
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    server = WBCReceiptMCPServer(
        audit_log_path=args.audit_log,
        brain_dir=args.brain_dir,
        html_path=args.html,
        hermes_run_dir=args.hermes_run_dir,
    )
    if args.http:
        try:
            server.run_http(host=args.host, port=args.port, auth_token=args.auth_token)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        server.run_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
