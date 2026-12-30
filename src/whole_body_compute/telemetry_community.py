"""Community Preview Read-Only Telemetry HUD Server (`body hud` fallback).

Provides a zero-Pro-secret loopback HTTP/WebSocket server for Open-Core Community
users: serves `body_telemetry.html` with `window.__WBC_TIER__ = "community"`,
live read-only Today/Coach/Hygiene snapshots, clean `200` boot envelopes, and
`402 pro_required` airlock responses for Pro-only mutations and Obsidian bridge.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import logging
import os
import subprocess
from pathlib import Path
from typing import Any

from aiohttp import WSMsgType, web

from whole_body_compute.core.local_http import (
    is_loopback_origin,
    make_aiohttp_health_handler,
    validate_loopback_headers,
)

logger = logging.getLogger("whole_body_compute.telemetry_community")

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
_BUNDLED_HTML_PATH = Path(__file__).resolve().parent / "assets" / "body_telemetry.html"
UPGRADE_CHECKOUT_URL = "https://wholebodycompute.com/checkout/pro"
PRO_AIRLOCK_MESSAGE = "Upgrade to Whole Body Compute Pro ($29/mo) to unlock this action."
_TIER_MARKER_SCRIPT = '<script id="wbc-tier-bootstrap">window.__WBC_TIER__ = "community";</script>'


def _resolve_html_path() -> Path:
    """Resolve dashboard HTML: prefer repo `site/` (or exported `docs/`) in dev, else bundled asset."""
    if (ROOT_DIR / "pyproject.toml").is_file():
        for rel in (("site", "body_telemetry.html"), ("docs", "body_telemetry.html")):
            candidate = ROOT_DIR.joinpath(*rel)
            if candidate.is_file():
                return candidate
    return _BUNDLED_HTML_PATH


def _resolve_assets_dir() -> Path | None:
    """Resolve static `/assets` directory across dev repo and bundled package layouts."""
    candidates: list[Path] = []
    if (ROOT_DIR / "pyproject.toml").is_file():
        candidates.extend([ROOT_DIR / "site" / "assets", ROOT_DIR / "docs" / "assets"])
    candidates.append(Path(__file__).resolve().parent / "assets")
    return next((c for c in candidates if c.is_dir()), None)


def _inject_community_tier_marker(html: str) -> str:
    """Inject `window.__WBC_TIER__ = "community";` right before `</head>`."""
    if 'id="wbc-tier-bootstrap"' in html:
        return html
    idx = html.lower().find("</head>")
    if idx != -1:
        return f"{html[:idx]}{_TIER_MARKER_SCRIPT}\n{html[idx:]}"
    return f"{_TIER_MARKER_SCRIPT}\n{html}"


def _read_community_html() -> str | None:
    path = _resolve_html_path()
    try:
        return path.read_text(encoding="utf-8") if path.is_file() else None
    except OSError:
        return None


def _validate_telemetry_origin(origin: str, path: str) -> tuple[bool, str]:
    if origin.strip().lower() == "app://obsidian.md":
        if path.startswith("/api/obsidian/"):
            return (True, "ok")
        return (False, "Origin app://obsidian.md is only permitted on /api/obsidian/* endpoints")
    if is_loopback_origin(origin):
        return (True, "ok")
    return (False, f"Forbidden non-loopback Origin on telemetry daemon: {origin}")


def _pro_required_response(feature: str) -> web.Response:
    return web.json_response(
        {
            "status": "pro_required",
            "tier": "community",
            "feature": feature,
            "upgrade_url": UPGRADE_CHECKOUT_URL,
            "message": PRO_AIRLOCK_MESSAGE,
        },
        status=402,
    )


def _make_static_json_handler(payload: dict[str, Any]) -> Any:
    async def _handler(_request: web.Request) -> web.Response:
        return web.json_response(dict(payload))

    return _handler


def _make_pro_airlock_handler(feature: str) -> Any:
    async def _handler(_request: web.Request) -> web.Response:
        return _pro_required_response(feature)

    return _handler


async def handle_community_index(_request: web.Request) -> web.Response:
    """Serve `body_telemetry.html` with `window.__WBC_TIER__ = "community";` injected."""
    raw_html = await asyncio.to_thread(_read_community_html)
    if raw_html is None:
        raw_html = (
            "<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'>"
            "<title>Whole Body Compute — Community Preview</title></head>"
            "<body><h1>Whole Body Compute Community Preview</h1>"
            "<p>Dashboard HTML asset not found; use <code>body coach</code> or "
            "<code>body audit-spend</code> in Terminal.</p></body></html>"
        )
    return web.Response(text=_inject_community_tier_marker(raw_html), content_type="text/html")


async def handle_community_index_redirect(_request: web.Request) -> web.StreamResponse:
    raise web.HTTPFound("/")


async def handle_community_coach_today(request: web.Request) -> web.Response:
    """Read-only `GET /api/coach/today` via `build_daily_coach_snapshot`."""
    from whole_body_compute.daily_coach import build_daily_coach_snapshot
    from whole_body_compute.onboarding.community_value_cap import (
        COMMUNITY_MONTHLY_NUDGE_USD,
        COMMUNITY_MONTHLY_VALUE_CAP_USD,
        evaluate_community_value_gate,
        next_month_reset_label,
    )

    include_archived = request.query.get("include_archived", "0").lower() in ("1", "true", "yes")
    resets_on = next_month_reset_label()
    try:
        from whole_body_compute.cli.commands.pro_and_immune import (
            _count_daily_flushes_today,
        )
        from whole_body_compute.organs.immune.streak_state import (
            get_cached_monthly_value_state,
        )

        snapshot = await asyncio.to_thread(build_daily_coach_snapshot, include_archived=include_archived)
        flushes_used = await asyncio.to_thread(_count_daily_flushes_today)
        monthly_state = await asyncio.to_thread(get_cached_monthly_value_state)
        monthly_usd_saved = round(max(0.0, float(monthly_state.get("usd_saved", 0.0) or 0.0)), 4)
        gate = evaluate_community_value_gate(
            "context_flush",
            monthly_usd_saved,
            nudge_80_already_shown=bool(monthly_state.get("nudge_80_shown")),
            active_tier="community",
        )
        cap_usd = float(gate.get("monthly_value_cap_usd", COMMUNITY_MONTHLY_VALUE_CAP_USD))
        nudge_usd = float(gate.get("monthly_nudge_usd", COMMUNITY_MONTHLY_NUDGE_USD))
        remaining_usd = round(max(0.0, float(gate.get("remaining_free_usd", cap_usd - monthly_usd_saved))), 4)
        resets_on = str(gate.get("resets_on") or resets_on)
        payload = {
            **dict(snapshot),
            "tier": "community",
            "monthly_usd_saved": monthly_usd_saved,
            "monthly_value_cap_usd": cap_usd,
            "monthly_nudge_usd": nudge_usd,
            "remaining_free_usd": remaining_usd,
            "resets_on": resets_on,
            "value_cap_exceeded": bool(monthly_usd_saved >= cap_usd),
            "daily_flushes_used": flushes_used,
            "daily_flush_limit": None,
        }
    except Exception as exc:  # noqa: BLE001
        logger.debug("Community /api/coach/today fallback on error: %s", exc)
        payload = {
            "status": "degraded",
            "tier": "community",
            "error": str(exc),
            "harnesses": [],
            "cards": [],
            "monthly_usd_saved": 0.0,
            "monthly_value_cap_usd": COMMUNITY_MONTHLY_VALUE_CAP_USD,
            "monthly_nudge_usd": COMMUNITY_MONTHLY_NUDGE_USD,
            "remaining_free_usd": COMMUNITY_MONTHLY_VALUE_CAP_USD,
            "resets_on": resets_on,
            "value_cap_exceeded": False,
            "daily_flushes_used": 0,
            "daily_flush_limit": None,
        }
    return web.json_response(payload)


async def handle_community_coach(request: web.Request) -> web.Response:
    """Read-only `GET /api/coach` via `build_coach_report`."""
    from whole_body_compute.coach import build_coach_report

    mode = request.query.get("mode", "auto")
    window = request.query.get("window", "all")
    include_benchmarks = request.query.get("include_benchmarks", "0").lower() in ("1", "true", "yes")
    try:
        days = int(request.query.get("days", "30"))
    except ValueError:
        days = 30
    try:
        report = await asyncio.to_thread(
            build_coach_report,
            mode=mode,
            window_days=days,
            shield_window=window,
            include_benchmarks=include_benchmarks,
        )
        payload = {**dict(report), "tier": "community"}
    except Exception as exc:  # noqa: BLE001
        logger.debug("Community /api/coach fallback on error: %s", exc)
        payload = {"status": "degraded", "tier": "community", "error": str(exc), "next_actions": []}
    return web.json_response(payload)


async def handle_community_hygiene(request: web.Request) -> web.Response:
    """Read-only `GET /api/hygiene` via `collect_hygiene_audit`."""
    from whole_body_compute.finops.hygiene_audit import collect_hygiene_audit

    try:
        days = max(1, int(request.query.get("days", "7")))
    except (TypeError, ValueError):
        days = 7
    anonymize_paths = request.query.get("anonymize_paths", "0").lower() in ("1", "true", "yes")
    try:
        report = await asyncio.to_thread(
            collect_hygiene_audit, days=days, repo_dir=Path.cwd(), anonymize_paths=anonymize_paths
        )
        payload = {**dict(report), "status": "ok", "tier": "community"}
    except Exception as exc:  # noqa: BLE001
        logger.debug("Community /api/hygiene fallback on error: %s", exc)
        payload = {
            "status": "degraded", "tier": "community", "error": str(exc),
            "window_days": days, "hygiene_score": 0, "recommendations": [],
        }
    return web.json_response(payload)


async def handle_community_ws(request: web.Request) -> web.WebSocketResponse:
    """Minimal WebSocket endpoint announcing Community tier without streaming Pro vitals."""
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    try:
        await ws.send_json({"type": "tier", "tier": "community"})
        async for msg in ws:
            if msg.type == WSMsgType.TEXT and '"ping"' in msg.data:
                await ws.send_json({"type": "pong", "tier": "community"})
            elif msg.type == WSMsgType.ERROR:
                logger.debug("Community WebSocket error: %s", ws.exception())
    except Exception as exc:  # noqa: BLE001
        logger.debug("Community WebSocket closed: %s", exc)
    return ws


def build_community_telemetry_app() -> web.Application:
    """Build the loopback-guarded Community Preview `aiohttp.web.Application`."""

    @web.middleware
    async def community_loopback_middleware(request: web.Request, handler: Any) -> Any:
        is_obsidian = request.path.startswith("/api/obsidian/")
        ok, code, reason = validate_loopback_headers(
            request.headers,
            path=request.path,
            allow_missing_host=False,
            origin_validator=_validate_telemetry_origin,
            check_sec_fetch_site=not is_obsidian,
        )
        if not ok:
            return web.json_response({"error": reason, "status": "error"}, status=code)
        if not is_obsidian and request.method in ("POST", "PUT", "PATCH", "DELETE"):
            ctype = (request.content_type or "").strip().lower()
            if ctype in (
                "text/plain",
                "application/x-www-form-urlencoded",
                "multipart/form-data",
            ) or ctype.startswith("text/"):
                return web.json_response(
                    {
                        "error": "Cross-origin form Content-Type forbidden; use application/json",
                        "status": "error",
                    },
                    status=403,
                )
            has_body = (request.content_length or 0) > 0 or "Transfer-Encoding" in request.headers
            if has_body and ctype != "application/json":
                return web.json_response(
                    {
                        "error": "Content-Type application/json required for mutation payloads",
                        "status": "error",
                    },
                    status=403,
                )
            is_browser = (
                "Origin" in request.headers
                or "Sec-Fetch-Mode" in request.headers
                or "Sec-Fetch-Site" in request.headers
            )
            if is_browser and request.headers.get("X-WBC-CSRF", "").strip() == "":
                return web.json_response(
                    {
                        "error": "Missing X-WBC-CSRF header on browser mutation request",
                        "status": "error",
                    },
                    status=403,
                )
        return await handler(request)

    app = web.Application(middlewares=[community_loopback_middleware])
    app.router.add_get("/", handle_community_index)
    app.router.add_get("/index.html", handle_community_index_redirect)
    app.router.add_get(
        "/health",
        make_aiohttp_health_handler("telemetry", extra_fn=lambda _req: {"tier": "community"}),
    )
    assets_dir = _resolve_assets_dir()
    if assets_dir is not None:
        app.router.add_static("/assets", assets_dir)

    app.router.add_get("/ws", handle_community_ws)
    app.router.add_get("/api/coach/today", handle_community_coach_today)
    app.router.add_get("/api/coach", handle_community_coach)
    app.router.add_get("/api/hygiene", handle_community_hygiene)

    async def _finops_universal(request: web.Request) -> web.Response:
        return web.json_response(
            {"status": "ok", "tier": "community", "available": False, "window": request.query.get("window", "today")}
        )

    async def _community_vitals(_request: web.Request) -> web.Response:
        def _probe_hardware() -> dict[str, Any]:
            try:
                import psutil

                vm = psutil.virtual_memory()
                total_gb = round(float(vm.total) / (1024**3), 1)
                free_gb = round(float(vm.available) / (1024**3), 2)
                return {
                    "ram_total_gb": total_gb,
                    "ram_free_gb": free_gb,
                    "ram_used_pct": round(float(vm.percent), 1),
                    "thermal_pressure": "nominal",
                }
            except Exception:  # noqa: BLE001
                return {}

        hw = await asyncio.to_thread(_probe_hardware)
        return web.json_response({"status": "ok", "tier": "community", "hardware": hw})

    app.router.add_get("/api/finops/universal", _finops_universal)
    app.router.add_get("/api/vitals", _community_vitals)
    for route, payload in (
        ("/api/conversations/sync", {"status": "ok", "tier": "community", "conversations": []}),
        ("/api/subagent-stats", {"status": "ok", "tier": "community", "available": False}),
        ("/api/bicameral-comparison", {"status": "ok", "tier": "community", "available": False}),
        ("/api/metrics", {"status": "ok", "tier": "community", "pillars": {}}),
        ("/api/canonical-metrics", {"status": "ok", "tier": "community", "pillars": {}}),
        ("/api/coach/recommendations/impact", {"status": "ok", "tier": "community", "summary": {}, "items": []}),
        ("/api/savings/tools", {"status": "ok", "tier": "community", "tools": []}),
    ):
        app.router.add_get(route, _make_static_json_handler(payload))
    app.router.add_post("/api/telemetry/ui-event", _make_static_json_handler({"status": "ok", "tier": "community"}))

    for route, feat in (
        ("/api/coach/today/action", "today_actions"),
        ("/api/coach/thread/review", "today_actions"),
        ("/api/coach/leaks/dismiss", "today_actions"),
        ("/api/flush", "glymphatic_flush"),
        ("/api/sweep", "cephalic_prewarm"),
        ("/api/localbench/run", "telemetry_dashboard"),
        ("/api/trigger/{organ}", "telemetry_dashboard"),
        ("/api/conversations/{conv_id}/open", "today_actions"),
        ("/api/conversations/{conv_id}/archive", "today_actions"),
    ):
        app.router.add_post(route, _make_pro_airlock_handler(feat))

    for method in ("GET", "POST", "DELETE", "PATCH"):
        app.router.add_route(method, "/api/obsidian/{tail:.*}", _make_pro_airlock_handler("obsidian_bridge"))

    return app


def serve_community_telemetry(host: str = "127.0.0.1", port: int = 9383, *, open_browser: bool = False) -> None:
    """Start the Community Preview read-only telemetry server on `host:port`."""
    from whole_body_compute.port_registry import (
        record_service_port,
        select_or_step_bind_port,
    )

    bind_port, status = select_or_step_bind_port("telemetry", preferred_port=port, host=host)
    if status == "already_running_same_uid":
        print(f"Whole Body Compute Community Preview already active on http://{host}:{bind_port} (same UID {os.getuid()}) — exiting cleanly.")
        if open_browser:
            subprocess.Popen(["open", f"http://{host}:{bind_port}"])
        return

    print(f"Whole Body Compute Community Preview (read-only Today) starting on http://{host}:{bind_port}")
    app = build_community_telemetry_app()
    if bind_port > 0:
        with contextlib.suppress(OSError):
            record_service_port("telemetry", bind_port)
    if open_browser:
        subprocess.Popen(["open", f"http://{host}:{bind_port}"])
    try:
        web.run_app(app, host=host, port=bind_port, print=print)
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
            raise
        retry_port, retry_status = select_or_step_bind_port("telemetry", preferred_port=bind_port, host=host)
        if retry_status == "already_running_same_uid":
            print(f"Whole Body Compute Community Preview already active on http://{host}:{retry_port} (same UID {os.getuid()}) — exiting cleanly.")
            return
        if retry_port > 0:
            with contextlib.suppress(OSError):
                record_service_port("telemetry", retry_port)
        print(f"Whole Body Compute Community Preview (read-only Today) starting on http://{host}:{retry_port}")
        web.run_app(app, host=host, port=retry_port, print=print)


__all__ = [
    "PRO_AIRLOCK_MESSAGE",
    "UPGRADE_CHECKOUT_URL",
    "build_community_telemetry_app",
    "serve_community_telemetry",
]
