"""
Whole Body Compute FinOps API Proxy (`body proxy`) HTTP/SSE Gateway.

Binds `127.0.0.1:9381` using `aiohttp.web` + `httpx.AsyncClient`:
- Deterministic Anthropic `cache_control` injection (up to 4 breakpoints)
- OpenAI `stream_options.include_usage` injection
- Pre-egress `redact_secrets` scrubbing over message/system text
- Opt-in `<0.5ms` prose-only em-dash & invisible watermark hygiene
- Local model slug fast-path (`gemma*`, `qwen*`, `llama*`, `voicefi-*`, `mlx/*`, `ollama/*`)
- Community 250/day fail-open metering (never returns 402/429)
- Per-client & per-workflow FinOps telemetry in `proxy_finops_ledger`
"""

from __future__ import annotations

import copy
import errno
import json
import os
import time
import urllib.request
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Optional

import httpx
from aiohttp import web

from whole_body_compute.core.env import wbc_bool_env, wbc_is_testing, wbc_str_env
from whole_body_compute.core.local_http import make_aiohttp_loopback_middleware
from whole_body_compute.license import LicenseManager
from whole_body_compute.organs.immune_hygiene import (
    auto_heal_em_dash,
    auto_heal_invisible_marks,
)
from whole_body_compute.proxy import ProxyConfig
from whole_body_compute.proxy import chore_router as _chore_router_mod
from whole_body_compute.proxy.cache_injector import (
    inject_anthropic_ephemeral_cache,
    prepare_openai_request,
)
from whole_body_compute.proxy.prefix_stabilizer import (
    compact_aged_tool_outputs,
    stabilize_prompt_prefix,
)
from whole_body_compute.proxy.pricing import (
    DEFAULT_FRONTIER_SONNET,
    compute_proxy_call_cost,
    is_claude_cli_model_slug,
    is_local_model_slug,
    is_xai_model_slug,
    resolve_claude_cli_baseline_model,
    strip_xai_model_prefix,
)
from whole_body_compute.proxy.sse_stream import SSEFrameScanner
from whole_body_compute.redaction import redact_secrets
from whole_body_compute.shield import (
    get_proxy_client_summary,
    record_proxy_call,
    record_shield_event,
)

try:
    from whole_body_compute.proxy import claude_cli_runner as _claude_cli_mod
except ImportError:  # pragma: no cover - clean-room fallback guard
    _claude_cli_mod = None  # type: ignore[assignment]

_HOP_BY_HOP_HEADERS = frozenset(
    {
        "host",
        "content-length",
        "transfer-encoding",
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "upgrade",
    }
)

_FALLBACK_LOCAL_ENDPOINTS: tuple[str, ...] = (
    "http://127.0.0.1:9379",
    "http://127.0.0.1:11434",
)
_XAI_FAST_CHORE_MODEL = "grok-4-fast"
_FALLBACK_CREATIVE_MARKERS = (
    "brand voice",
    "ghostwrite",
    "ghostwriting",
    "newsletter",
    "essay",
    "chapter",
)
_FALLBACK_CHORE_RE_TERMS = (
    "extract",
    "json",
    "csv",
    "seo slug",
    "seo-slug",
    "seo_slug",
    "slug",
    "classify",
    "classification",
    "categorize",
    "parse",
    "schema",
    "tag",
    "tags",
    "summarize into json",
    "format as json",
    "summarize",
    "summary",
    "digest",
    "triage",
)


def _is_chore_router_available() -> bool:
    return not bool(getattr(_chore_router_mod, "__wbc_pro_stub__", False))


def _resolve_default_local_endpoints() -> tuple[str, ...]:
    if _is_chore_router_available():
        eps = getattr(_chore_router_mod, "DEFAULT_LOCAL_ENDPOINTS", None)
        if isinstance(eps, (tuple, list)) and eps:
            return tuple(str(e) for e in eps)
    return _FALLBACK_LOCAL_ENDPOINTS


def _safe_load_clients_config() -> dict[str, dict[str, Any]]:
    if not _is_chore_router_available():
        return {}
    try:
        loaded = _chore_router_mod.load_clients_config()
        return loaded if isinstance(loaded, dict) else {}
    except Exception:
        return {}


_DEFAULT_LOCAL_ENDPOINTS: tuple[str, ...] = _resolve_default_local_endpoints()


def _check_local_specialist_warm() -> bool:
    """Check whether local MLX (:9379) or Ollama (:11434) is warm without probing :9380/:9381."""
    if wbc_is_testing(include_pytest=True):
        return wbc_bool_env("WBC_MOCK_SCOUT_WARM")
    for url in ("http://127.0.0.1:9379/health", "http://127.0.0.1:11434/api/tags"):
        try:
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=0.05) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            continue
    return False


def _filter_upstream_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Preserve auth & API version headers verbatim while stripping hop-by-hop headers."""
    out: dict[str, str] = {}
    for k, v in headers.items():
        if k.lower() in _HOP_BY_HOP_HEADERS:
            continue
        out[k] = v
    return out


def _redact_text_value(text: str) -> tuple[str, int]:
    if not text:
        return text, 0
    redacted = redact_secrets(text)
    if redacted != text:
        return redacted, 1
    return text, 0


def _redact_request_payload(body: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """
    Run pre-egress `redact_secrets` over `system` and `messages[*].content` text
    without mutating the caller's dict or touching auth headers.
    """
    working = copy.deepcopy(body)
    secrets_blocked = 0

    system = working.get("system")
    if isinstance(system, str):
        new_sys, cnt = _redact_text_value(system)
        working["system"] = new_sys
        secrets_blocked += cnt
    elif isinstance(system, list):
        for blk in system:
            if isinstance(blk, dict) and blk.get("type") == "text" and isinstance(blk.get("text"), str):
                new_t, cnt = _redact_text_value(blk["text"])
                blk["text"] = new_t
                secrets_blocked += cnt

    messages = working.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if isinstance(content, str):
                new_c, cnt = _redact_text_value(content)
                msg["content"] = new_c
                secrets_blocked += cnt
            elif isinstance(content, list):
                for blk in content:
                    if isinstance(blk, dict) and isinstance(blk.get("text"), str):
                        if blk.get("type") in ("thinking", "redacted_thinking"):
                            continue
                        new_t, cnt = _redact_text_value(blk["text"])
                        blk["text"] = new_t
                        secrets_blocked += cnt

    return working, secrets_blocked


def _heal_prose_string(text: str) -> tuple[str, int]:
    if not text:
        return text, 0
    healed, c1 = auto_heal_em_dash(text)
    healed, c2 = auto_heal_invisible_marks(healed)
    return healed, c1 + c2


def _heal_non_streaming_response(data: dict[str, Any], provider: str) -> int:
    """Apply opt-in em-dash & invisible mark hygiene to non-streaming prose responses."""
    healed_count = 0
    if provider in ("openai", "xai"):
        choices = data.get("choices")
        if isinstance(choices, list):
            for ch in choices:
                if not isinstance(ch, dict):
                    continue
                msg = ch.get("message")
                if isinstance(msg, dict) and isinstance(msg.get("content"), str) and not msg.get("tool_calls"):
                    new_t, cnt = _heal_prose_string(msg["content"])
                    if cnt > 0:
                        msg["content"] = new_t
                        healed_count += cnt
        return healed_count

    content = data.get("content")
    if isinstance(content, list):
        for blk in content:
            if isinstance(blk, dict) and blk.get("type") == "text" and isinstance(blk.get("text"), str):
                new_t, cnt = _heal_prose_string(blk["text"])
                if cnt > 0:
                    blk["text"] = new_t
                    healed_count += cnt
    return healed_count


def _extract_non_streaming_usage(data: dict[str, Any], provider: str) -> tuple[int, int, int, int]:
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return 0, 0, 0, 0
    if provider in ("openai", "xai"):
        prompt_tok = int(usage.get("prompt_tokens") or 0)
        details = usage.get("prompt_tokens_details")
        cached = int(details.get("cached_tokens") or 0) if isinstance(details, dict) else 0
        return max(0, prompt_tok - cached), 0, cached, int(usage.get("completion_tokens") or 0)

    return (
        int(usage.get("input_tokens") or 0),
        int(usage.get("cache_creation_input_tokens") or 0),
        int(usage.get("cache_read_input_tokens") or 0),
        int(usage.get("output_tokens") or 0),
    )


def _estimate_prefix_tokens_for_missed_cap(body: dict[str, Any]) -> int:
    """Conservative token estimate of cacheable prefix when Community 250/day cap is exceeded."""
    total_bytes = 0
    for key in ("tools", "system"):
        val = body.get(key)
        if val:
            total_bytes += len(json.dumps(val, ensure_ascii=False).encode("utf-8"))
    msgs = body.get("messages")
    if isinstance(msgs, list) and len(msgs) >= 2:
        total_bytes += len(json.dumps(msgs[:-1], ensure_ascii=False).encode("utf-8"))
    return total_bytes // 4


def _resolve_client_and_workflow(
    request: web.Request,
    clients_cfg: dict[str, dict[str, Any]],
) -> tuple[str, str, dict[str, Any]]:
    client_slug = (
        request.match_info.get("client_slug")
        or request.headers.get("x-wbc-client")
        or "untagged"
    ).strip() or "untagged"
    workflow_slug = (
        request.match_info.get("workflow_slug")
        or request.headers.get("x-wbc-workflow")
        or ""
    ).strip()
    return client_slug, workflow_slug, clients_cfg.get(client_slug, {})


def _is_anti_slop_enabled(
    config: ProxyConfig,
    request: web.Request,
    client_entry: dict[str, Any],
) -> bool:
    hdr = request.headers.get("x-wbc-hygiene", "").strip().lower()
    if hdr in ("em-dash", "all", "1", "true", "on"):
        return True
    if hdr in ("off", "0", "false", "none"):
        return False
    if client_entry.get("anti_slop") is True:
        return True
    return bool(config.anti_slop)


def _check_community_cache_allowance(
    config: ProxyConfig,
    *,
    db_path: Path | str | None,
    license_mgr: LicenseManager,
) -> tuple[bool, int]:
    """
    Fail-open Community metering (`$60/mo` value cap, or optional legacy `community_daily_cache_cap`).
    Returns `(cache_injection_allowed, cached_calls_today)`. Never raises or blocks.
    """
    try:
        summary = get_proxy_client_summary(window="today", db_path=db_path)
        cached_today = int(summary.get("cached_calls_today") or 0)
    except Exception:
        cached_today = 0

    try:
        tier = license_mgr.get_active_tier()
    except Exception:
        tier = "community"

    if tier in ("pro", "team", "enterprise"):
        return True, cached_today

    if config.community_daily_cache_cap is not None:
        return cached_today < config.community_daily_cache_cap, cached_today

    try:
        from whole_body_compute.onboarding.community_value_cap import (
            evaluate_community_value_gate,
        )
        from whole_body_compute.organs.immune.streak_state import (
            get_cached_monthly_value_state,
            record_monthly_value_delta,
        )

        monthly_st = get_cached_monthly_value_state()
        gate = evaluate_community_value_gate(
            "proxy_cache",
            float(monthly_st.get("usd_saved", 0.0)),
            nudge_80_already_shown=bool(monthly_st.get("nudge_80_shown", False)),
            active_tier=tier,
        )
        if gate.get("should_mark_nudge_80_shown") and gate.get("soft_nudge"):
            import sys

            print(gate["soft_nudge"], file=sys.stderr, flush=True)
            record_monthly_value_delta(usd_delta=0.0, mark_nudge_80_shown=True)
        return bool(gate.get("allowed", True)), cached_today
    except Exception:
        return True, cached_today


def _fallback_anthropic_to_openai_payload(body: dict[str, Any], model: str) -> dict[str, Any]:
    messages: list[dict[str, Any]] = []
    system = body.get("system")
    if isinstance(system, str) and system.strip():
        messages.append({"role": "system", "content": system})
    elif isinstance(system, list):
        sys_parts = [
            str(b.get("text", ""))
            for b in system
            if isinstance(b, dict) and b.get("type") == "text" and b.get("text")
        ]
        if sys_parts:
            messages.append({"role": "system", "content": "\n".join(sys_parts)})
    for msg in body.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user")
        content = msg.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
        elif isinstance(content, list):
            parts = [
                str(b.get("text", ""))
                for b in content
                if isinstance(b, dict) and b.get("type") == "text" and b.get("text")
            ]
            messages.append({"role": role, "content": "\n".join(parts)})
    payload: dict[str, Any] = {"model": model, "messages": messages, "stream": False}
    if body.get("max_tokens") is not None:
        payload["max_tokens"] = int(body["max_tokens"])
    if body.get("temperature") is not None:
        payload["temperature"] = body["temperature"]
    return payload


def _fallback_openai_to_anthropic_response(oai_resp: dict[str, Any], *, model: str) -> dict[str, Any]:
    choices = oai_resp.get("choices") or []
    text = ""
    if choices and isinstance(choices[0], dict):
        msg = choices[0].get("message") or {}
        if isinstance(msg, dict):
            text = str(msg.get("content") or "")
    usage = oai_resp.get("usage") or {}
    return {
        "id": f"msg_wbc_local_{int(time.time() * 1000)}",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
        },
    }


async def _forward_local_fast_path(
    *,
    http_client: httpx.AsyncClient,
    local_endpoints: Iterable[str],
    provider: str,
    body: dict[str, Any],
    model: str,
) -> tuple[dict[str, Any], int]:
    """Forward local model slug (`gemma*`, `qwen*`, etc.) directly to :9379 / :11434."""
    if provider == "anthropic":
        if _is_chore_router_available():
            oai_payload = _chore_router_mod._anthropic_to_openai_payload(body, model)
        else:
            oai_payload = _fallback_anthropic_to_openai_payload(body, model)
    else:
        oai_payload = copy.deepcopy(body)
        oai_payload["stream"] = False

    for base_url in local_endpoints:
        url = f"{base_url.rstrip('/')}/v1/chat/completions"
        try:
            resp = await http_client.post(url, json=oai_payload, timeout=30.0)
            if resp.status_code != 200:
                continue
            oai_data = resp.json()
            if provider == "anthropic":
                if _is_chore_router_available():
                    return _chore_router_mod._openai_to_anthropic_response(oai_data, model=model), 200
                return _fallback_openai_to_anthropic_response(oai_data, model=model), 200
            return oai_data, 200
        except Exception:
            continue

    return {"error": {"type": "local_unavailable", "message": "No local Metal/Ollama endpoint reachable"}}, 503


def _is_xai_already_fast_model(model: str) -> bool:
    low = strip_xai_model_prefix(model).lower()
    return ("fast" in low) or ("mini" in low)


def _classify_xai_chore_tier(
    payload: dict[str, Any],
    headers: Mapping[str, str],
    *,
    default_chore: str,
) -> str | None:
    """
    Classify an xAI Grok `/v1/chat/completions` request into `"local"`, `"grok-4-fast"`,
    or `None` (keep Frontier `grok-4` / `grok-3`). Works in both Pro and Open-Core modes.
    """
    norm_hdrs = {str(k).lower(): str(v).strip() for k, v in headers.items()}
    route_hdr = norm_hdrs.get("x-wbc-route", "").lower()
    task_hdr = norm_hdrs.get("x-wbc-task", "").lower()

    if route_hdr in ("frontier", "cloud"):
        return None
    if bool(payload.get("reasoning_effort")) or bool(payload.get("thinking")):
        return None
    tools = payload.get("tools")
    if isinstance(tools, list) and len(tools) > 2:
        return None

    # Check multimodal blocks or creative locks
    text_parts: list[str] = []
    for msg in payload.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            text_parts.append(content)
        elif isinstance(content, list):
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = str(blk.get("type") or "").lower()
                if btype in ("image", "document", "image_url", "input_image", "input_file"):
                    return None
                if isinstance(blk.get("text"), str):
                    text_parts.append(blk["text"])

    joined_low = "\n".join(text_parts).lower()
    if any(m in joined_low for m in _FALLBACK_CREATIVE_MARKERS):
        return None

    # Determine target tier ("local" vs "grok-4-fast")
    if route_hdr == "local":
        target_tier = "local"
    elif route_hdr in ("fast", "grok-4-fast", "haiku"):
        target_tier = "grok-4-fast"
    elif default_chore == "local":
        target_tier = "local"
    else:
        target_tier = "grok-4-fast"

    # Explicit route or task override
    if route_hdr in ("local", "fast", "grok-4-fast", "haiku") or task_hdr == "chore":
        return target_tier

    # Reuse chore_router complexity check if available, plus digest/triage fallback
    if _is_chore_router_available():
        dec = _chore_router_mod.classify_request_complexity(
            payload,
            headers,
            default_chore_tier="local" if target_tier == "local" else "haiku",
        )
        if dec.should_downshift:
            return "local" if dec.target_tier == "local" else "grok-4-fast"

    raw_max = payload.get("max_tokens") or payload.get("max_completion_tokens")
    try:
        max_tok = int(raw_max) if raw_max is not None else 4096
    except (TypeError, ValueError):
        max_tok = 4096
    if max_tok <= 1024 and any(term in joined_low for term in _FALLBACK_CHORE_RE_TERMS):
        return target_tier
    return None


def _validate_xai_local_json(payload: dict[str, Any], headers: Mapping[str, str], oai_data: dict[str, Any]) -> bool:
    choices = oai_data.get("choices") or []
    text = ""
    if choices and isinstance(choices[0], dict):
        msg = choices[0].get("message") or {}
        if isinstance(msg, dict):
            text = str(msg.get("content") or "")
    if not text.strip():
        return False
    expect_json = str(headers.get("x-wbc-expect-json") or "").strip().lower() in ("1", "true", "yes")
    if not expect_json:
        rf = payload.get("response_format")
        if isinstance(rf, dict) and str(rf.get("type") or "").lower() in ("json_object", "json_schema"):
            expect_json = True
    if not expect_json:
        for msg in payload.get("messages") or []:
            if isinstance(msg, dict) and isinstance(msg.get("content"), str) and "json" in msg["content"].lower():
                expect_json = True
                break
    if not expect_json:
        return True
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            cleaned = "\n".join(lines[1:-1]).strip()
    try:
        json.loads(cleaned)
        return True
    except (ValueError, TypeError):
        return False


def _normalize_route_alias(raw: Any) -> str:
    if _is_chore_router_available() and hasattr(_chore_router_mod, "normalize_route_mode"):
        return str(_chore_router_mod.normalize_route_mode(raw))
    val = str(raw or "").strip().lower()
    if val in ("claude-cli", "claude_cli", "claude-code", "claude_code") or is_claude_cli_model_slug(val):
        return "claude_cli"
    return val


def _should_route_via_claude_cli(
    *,
    provider: str,
    requested_model: str,
    request: web.Request,
    cfg: ProxyConfig,
    client_entry: Mapping[str, Any],
) -> bool:
    if provider != "anthropic":
        return False
    hdr_route = _normalize_route_alias(request.headers.get("x-wbc-route", ""))
    if hdr_route == "claude_cli":
        return True
    if is_claude_cli_model_slug(requested_model):
        return True
    if hdr_route:
        return False
    if is_local_model_slug(requested_model):
        return False
    if _normalize_route_alias(client_entry.get("default_route")) == "claude_cli":
        return True
    return _normalize_route_alias(cfg.default_route) == "claude_cli"


def _resolve_claude_cli_baseline_model(
    requested_model: str,
    headers: Mapping[str, str],
    client_entry: Mapping[str, Any],
    cfg: ProxyConfig,
) -> str:
    hdr_base = (headers.get("x-wbc-baseline-model") or "").strip()
    if hdr_base:
        return hdr_base
    client_base = str(client_entry.get("baseline_model") or "").strip()
    if client_base:
        return client_base
    hdr_route_raw = (headers.get("x-wbc-route") or "").strip()
    if (
        (not requested_model or requested_model.strip().lower() in ("claude-cli", "claude_cli", "claude-code", "claude_code"))
        and is_claude_cli_model_slug(hdr_route_raw)
        and "/" in hdr_route_raw
    ):
        return resolve_claude_cli_baseline_model(
            hdr_route_raw,
            default_baseline=(cfg.claude_cli_baseline_model or DEFAULT_FRONTIER_SONNET),
        )
    return resolve_claude_cli_baseline_model(
        requested_model,
        default_baseline=(cfg.claude_cli_baseline_model or DEFAULT_FRONTIER_SONNET),
    )


_CFG_KEY = web.AppKey("config", ProxyConfig)
_DB_PATH_KEY = web.AppKey("db_path", Optional[Any])
_LOCAL_ENDPOINTS_KEY = web.AppKey("local_endpoints", tuple[str, ...])
_LICENSE_MGR_KEY = web.AppKey("license_manager", LicenseManager)
_CLIENTS_CFG_KEY = web.AppKey("clients_config", dict[str, dict[str, Any]])
_OWNS_CLIENT_KEY = web.AppKey("owns_http_client", bool)
_HTTP_CLIENT_KEY = web.AppKey("http_client", Optional[httpx.AsyncClient])
_CLAUDE_RUNNER_KEY = web.AppKey("claude_cli_runner", Optional[Any])


def create_proxy_app(
    config: ProxyConfig | None = None,
    *,
    http_client: httpx.AsyncClient | None = None,
    db_path: Path | str | None = None,
    clients_config: dict[str, dict[str, Any]] | None = None,
    local_endpoints: tuple[str, ...] = _DEFAULT_LOCAL_ENDPOINTS,
    license_manager: LicenseManager | None = None,
    claude_cli_runner: Any | None = None,
) -> web.Application:
    """Create and configure the `aiohttp.web.Application` for `body proxy`."""
    cfg = config or ProxyConfig()
    extra_hosts: list[str] = []
    if cfg.host and cfg.host.strip() not in ("", "0.0.0.0", "::"):
        extra_hosts.append(cfg.host.strip())
    env_allowed_hosts = wbc_str_env("WBC_PROXY_ALLOWED_HOSTS")
    if env_allowed_hosts:
        extra_hosts.extend(h.strip() for h in env_allowed_hosts.split(",") if h.strip())
    loopback_mw = make_aiohttp_loopback_middleware(
        extra_allowed_hosts=extra_hosts,
        check_sec_fetch_site=True,
    )
    app = web.Application(middlewares=[loopback_mw])
    app[_CFG_KEY] = cfg
    app[_DB_PATH_KEY] = db_path
    app[_LOCAL_ENDPOINTS_KEY] = local_endpoints
    app[_LICENSE_MGR_KEY] = license_manager or LicenseManager()
    app[_CLIENTS_CFG_KEY] = clients_config if clients_config is not None else _safe_load_clients_config()
    app[_OWNS_CLIENT_KEY] = http_client is None
    app[_HTTP_CLIENT_KEY] = http_client
    if claude_cli_runner is not None:
        app[_CLAUDE_RUNNER_KEY] = claude_cli_runner
    elif _claude_cli_mod is not None:
        app[_CLAUDE_RUNNER_KEY] = _claude_cli_mod.ClaudeCLIRunner(
            claude_bin=cfg.claude_cli_bin,
            max_concurrent=cfg.claude_cli_max_concurrent,
            timeout_s=cfg.claude_cli_timeout_s,
            proxy_port=cfg.port,
        )
    else:
        app[_CLAUDE_RUNNER_KEY] = None

    async def _on_startup(a: web.Application) -> None:
        if a[_HTTP_CLIENT_KEY] is None:
            a[_HTTP_CLIENT_KEY] = httpx.AsyncClient(timeout=120.0)

    async def _on_cleanup(a: web.Application) -> None:
        if a[_OWNS_CLIENT_KEY] and a[_HTTP_CLIENT_KEY] is not None:
            await a[_HTTP_CLIENT_KEY].aclose()
            a[_HTTP_CLIENT_KEY] = None

    app.on_startup.append(_on_startup)
    app.on_cleanup.append(_on_cleanup)

    async def handle_health(request: web.Request) -> web.Response:
        try:
            summary = get_proxy_client_summary(window="today", db_path=app[_DB_PATH_KEY])
            cached_today = int(summary.get("cached_calls_today") or 0)
            saved_today = float(summary.get("saved_today_usd") or 0.0)
        except Exception:
            cached_today = 0
            saved_today = 0.0
        return web.json_response(
            {
                "status": "ok",
                "service": "whole-body-compute-proxy",
                "cached_calls_today": cached_today,
                "saved_today_usd": round(saved_today, 4),
                "local_specialist_warm": _check_local_specialist_warm(),
            }
        )

    async def handle_passthrough(request: web.Request) -> web.Response:
        client = app[_HTTP_CLIENT_KEY]
        assert client is not None
        hdr_prov = request.headers.get("x-wbc-provider", "").strip().lower()
        auth_hdr = request.headers.get("authorization", "").strip()
        if hdr_prov == "xai" or auth_hdr.lower().startswith("bearer xai-"):
            upstream_base = cfg.xai_upstream.rstrip("/")
        elif hdr_prov == "openai":
            upstream_base = cfg.openai_upstream.rstrip("/")
        else:
            upstream_base = cfg.anthropic_upstream.rstrip("/")
        target_url = f"{upstream_base}{request.rel_url}"
        fwd_headers = _filter_upstream_headers(request.headers)
        raw_body = await request.read()
        resp = await client.request(
            request.method,
            target_url,
            content=raw_body if raw_body else None,
            headers=fwd_headers,
            timeout=60.0,
        )
        return web.Response(
            body=resp.content,
            status=resp.status_code,
            content_type=resp.headers.get("content-type", "application/json").split(";")[0],
        )

    async def _handle_completion(request: web.Request, *, provider: str) -> web.StreamResponse:
        start_perf = time.perf_counter()
        client = app[_HTTP_CLIENT_KEY]
        assert client is not None
        client_slug, workflow_slug, client_entry = _resolve_client_and_workflow(
            request, app[_CLIENTS_CFG_KEY]
        )
        anti_slop = _is_anti_slop_enabled(cfg, request, client_entry)

        try:
            raw_payload = await request.json()
        except Exception:
            return web.json_response({"error": {"type": "invalid_request_error", "message": "Invalid JSON"}}, status=400)

        if not isinstance(raw_payload, dict):
            return web.json_response({"error": {"type": "invalid_request_error", "message": "JSON object required"}}, status=400)

        requested_model = str(raw_payload.get("model") or "")
        hdr_provider = request.headers.get("x-wbc-provider", "").strip().lower()
        is_xai_req = provider == "openai" and (
            hdr_provider == "xai" or is_xai_model_slug(requested_model)
        )
        eff_provider = "xai" if is_xai_req else provider
        routed_model = strip_xai_model_prefix(requested_model) if is_xai_req else requested_model
        route_mode = "passthrough"
        cli_baseline_model: str | None = None
        bp_injected = 0
        missed_usd = 0.0
        secrets_blocked = 0
        slop_healed = 0
        u_in = cw_tok = cr_tok = out_tok = 0
        cli_reported_usd = 0.0
        ttfb_ms = 0.0
        status_code = 200

        # 1. Pre-egress secret scrubbing
        payload, secrets_blocked = _redact_request_payload(raw_payload)
        if is_xai_req and routed_model:
            payload["model"] = routed_model

        try:
            # 1.5 Opt-in local `claude-cli` subprocess route (bypasses chore_router creative & stream locks)
            if _should_route_via_claude_cli(
                provider=provider,
                requested_model=requested_model,
                request=request,
                cfg=cfg,
                client_entry=client_entry,
            ):
                route_mode = "claude_cli"
                routed_model = "claude-cli"
                cli_baseline_model = _resolve_claude_cli_baseline_model(
                    requested_model,
                    request.headers,
                    client_entry,
                    cfg,
                )
                claude_runner = app[_CLAUDE_RUNNER_KEY]
                if _claude_cli_mod is None or claude_runner is None:
                    status_code = 503
                    ttfb_ms = round((time.perf_counter() - start_perf) * 1000.0, 3)
                    return web.json_response(
                        {
                            "type": "error",
                            "error": {
                                "type": "api_error",
                                "message": "claude-cli runner is not available in this installation.",
                            },
                        },
                        status=status_code,
                    )

                peername = (
                    request.transport.get_extra_info("peername")
                    if request.transport is not None
                    else None
                )
                safe_ok, deny_reason = _claude_cli_mod.verify_claude_cli_request_safety(
                    remote=request.remote,
                    headers=request.headers,
                    peername=peername,
                )
                if not safe_ok:
                    status_code = 403
                    ttfb_ms = round((time.perf_counter() - start_perf) * 1000.0, 3)
                    return web.json_response(
                        _claude_cli_mod.build_anthropic_error_envelope("permission_error", deny_reason),
                        status=status_code,
                    )

                tok_ok, auth_reason = _claude_cli_mod.verify_claude_cli_token_auth(request.headers)
                if not tok_ok:
                    status_code = 401
                    ttfb_ms = round((time.perf_counter() - start_perf) * 1000.0, 3)
                    return web.json_response(
                        {
                            "type": "error",
                            "error": {
                                "type": "authentication_error",
                                "message": auth_reason,
                            },
                        },
                        status=status_code,
                    )

                if not bool(payload.get("stream")):
                    cli_res = await claude_runner.run_messages(payload)
                    status_code = cli_res.status_code
                    routed_model = cli_res.routed_model
                    ttfb_ms = round((time.perf_counter() - start_perf) * 1000.0, 3)
                    if status_code == 200:
                        if anti_slop:
                            slop_healed = _heal_non_streaming_response(cli_res.response, provider)
                        u_in = cli_res.uncached_input_tokens
                        cw_tok = cli_res.cache_write_tokens
                        cr_tok = cli_res.cache_read_tokens
                        out_tok = cli_res.output_tokens
                        cli_reported_usd = float(
                            getattr(cli_res, "subscription_equiv_usd", 0.0) or 0.0
                        )
                    return web.json_response(cli_res.response, status=status_code)

                cli_stream_state = _claude_cli_mod.ClaudeCLIStreamState()
                scanner = SSEFrameScanner(
                    provider="anthropic",
                    anti_slop=anti_slop,
                    start_time=start_perf,
                )
                agen = claude_runner.stream_messages_sse(payload, state=cli_stream_state).__aiter__()
                try:
                    try:
                        first_frame = await agen.__anext__()
                    except StopAsyncIteration:
                        first_frame = b""
                    except _claude_cli_mod.ClaudeCLIError as exc:
                        status_code = exc.status_code
                        ttfb_ms = round((time.perf_counter() - start_perf) * 1000.0, 3)
                        return web.json_response(exc.to_anthropic_error(), status=status_code)

                    stream_resp = web.StreamResponse(
                        status=200,
                        headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
                    )
                    await stream_resp.prepare(request)
                    if first_frame:
                        processed_first = scanner.process_chunk(first_frame)
                        if processed_first:
                            await stream_resp.write(processed_first)

                    async for raw_frame in agen:
                        processed = scanner.process_chunk(raw_frame)
                        if processed:
                            await stream_resp.write(processed)

                    tail = scanner.finalize()
                    if tail:
                        await stream_resp.write(tail)
                    await stream_resp.write_eof()
                finally:
                    if hasattr(agen, "aclose"):
                        await agen.aclose()
                    status_code = cli_stream_state.status_code
                    routed_model = cli_stream_state.routed_model or "claude-cli"

                if status_code < 400:
                    u_in = cli_stream_state.uncached_input_tokens or scanner.usage.uncached_input_tokens
                    cw_tok = cli_stream_state.cache_write_tokens or scanner.usage.cache_write_tokens
                    cr_tok = cli_stream_state.cache_read_tokens or scanner.usage.cache_read_tokens
                    out_tok = cli_stream_state.output_tokens or scanner.usage.output_tokens
                    cli_reported_usd = float(
                        getattr(cli_stream_state, "subscription_equiv_usd", 0.0) or 0.0
                    )
                    slop_healed = scanner.usage.slop_healed
                ttfb_ms = scanner.usage.ttfb_ms
                return stream_resp

            # 2. Local model slug fast-path
            if is_local_model_slug(requested_model):
                route_mode = "local_fast_path"
                resp_data, status_code = await _forward_local_fast_path(
                    http_client=client,
                    local_endpoints=app[_LOCAL_ENDPOINTS_KEY],
                    provider=provider,
                    body=payload,
                    model=requested_model,
                )
                ttfb_ms = round((time.perf_counter() - start_perf) * 1000.0, 3)
                if anti_slop and status_code == 200:
                    slop_healed = _heal_non_streaming_response(resp_data, provider)
                u_in, cw_tok, cr_tok, out_tok = _extract_non_streaming_usage(resp_data, provider)
                return web.json_response(resp_data, status=status_code)

            # 3. Bicameral Chore Router (Pro-only for Anthropic; xAI supports Local Metal & grok-4-fast downshift)
            req_route_hdr = request.headers.get("x-wbc-route", "").strip().lower()
            chore_enabled = cfg.chore_router or (
                req_route_hdr in ("auto", "haiku", "local", "fast", "grok-4-fast")
            )
            if eff_provider == "anthropic" and chore_enabled and not payload.get("stream") and _is_chore_router_available():
                default_chore = str(client_entry.get("default_route") or "haiku")
                decision = _chore_router_mod.classify_request_complexity(
                    payload,
                    request.headers,
                    default_chore_tier=default_chore if default_chore in ("haiku", "local") else "haiku",
                )
                if decision.should_downshift:
                    route_mode = f"chore_{decision.target_tier}"
                    resp_data, status_code, routed_model = await _chore_router_mod.route_and_execute_chore(
                        payload,
                        request.headers,
                        mode=decision.target_tier,
                        client=client,
                        anthropic_upstream=cfg.anthropic_upstream,
                        local_endpoints=app[_LOCAL_ENDPOINTS_KEY],
                    )
                    ttfb_ms = round((time.perf_counter() - start_perf) * 1000.0, 3)
                    if anti_slop and status_code == 200:
                        slop_healed = _heal_non_streaming_response(resp_data, eff_provider)
                    u_in, cw_tok, cr_tok, out_tok = _extract_non_streaming_usage(resp_data, eff_provider)
                    return web.json_response(resp_data, status=status_code)

            if eff_provider == "xai" and chore_enabled and not payload.get("stream"):
                default_xai_chore = str(client_entry.get("default_route") or "grok-4-fast").strip().lower()
                xai_chore_tier = _classify_xai_chore_tier(
                    payload,
                    request.headers,
                    default_chore=default_xai_chore,
                )
                if xai_chore_tier == "local":
                    local_target_model = getattr(_chore_router_mod, "DEFAULT_LOCAL_MODEL", "body-coder-mlx")
                    local_payload = copy.deepcopy(payload)
                    local_payload["model"] = local_target_model
                    local_payload["stream"] = False
                    for base_url in app[_LOCAL_ENDPOINTS_KEY]:
                        ep_url = f"{base_url.rstrip('/')}/v1/chat/completions"
                        try:
                            l_resp = await client.post(ep_url, json=local_payload, timeout=12.0)
                            if l_resp.status_code != 200:
                                continue
                            l_data = l_resp.json()
                            if not isinstance(l_data, dict) or not _validate_xai_local_json(payload, request.headers, l_data):
                                continue
                            route_mode = "chore_local"
                            routed_model = local_target_model
                            status_code = 200
                            ttfb_ms = round((time.perf_counter() - start_perf) * 1000.0, 3)
                            if anti_slop:
                                slop_healed = _heal_non_streaming_response(l_data, eff_provider)
                            u_in, cw_tok, cr_tok, out_tok = _extract_non_streaming_usage(l_data, eff_provider)
                            return web.json_response(l_data, status=200)
                        except (httpx.HTTPError, ValueError, TypeError, OSError):
                            continue
                    # Fail-open fallback to cloud `grok-4-fast` when local Metal is offline/invalid
                    if not _is_xai_already_fast_model(routed_model):
                        routed_model = _XAI_FAST_CHORE_MODEL
                        payload["model"] = routed_model
                        route_mode = "chore_grok_fast"
                elif xai_chore_tier == "grok-4-fast" and not _is_xai_already_fast_model(routed_model):
                    routed_model = _XAI_FAST_CHORE_MODEL
                    payload["model"] = routed_model
                    route_mode = "chore_grok_fast"

            # 3.5 Universal Prompt-Cache Prefix Stabilization & Post-Breakpoint Tool Aging
            if cfg.prefix_stabilization:
                payload, _ = stabilize_prompt_prefix(payload, enabled=True)
                payload, _, _ = compact_aged_tool_outputs(
                    payload,
                    max_turn_age=cfg.tool_aging_max_turns,
                    enabled=True,
                )

            # 4. Cache injection & Community 250/day fail-open metering
            if eff_provider == "anthropic":
                cache_allowed, _ = _check_community_cache_allowance(
                    cfg,
                    db_path=app[_DB_PATH_KEY],
                    license_mgr=app[_LICENSE_MGR_KEY],
                )
                if cache_allowed:
                    payload, bp_injected = inject_anthropic_ephemeral_cache(payload, enabled=True)
                    if bp_injected > 0:
                        route_mode = "ephemeral_cache"
                else:
                    # Fail-open passthrough: never return 402/429, record missed savings
                    route_mode = "community_cap_passthrough"
                    est_prefix_tok = _estimate_prefix_tokens_for_missed_cap(payload)
                    if est_prefix_tok > 0:
                        missed_receipt = compute_proxy_call_cost(
                            requested_model,
                            cache_read_tokens=est_prefix_tok,
                        )
                        missed_usd = max(0.0, missed_receipt.net_usd_saved)
                upstream_url = f"{cfg.anthropic_upstream.rstrip('/')}/v1/messages"
            elif eff_provider == "xai":
                payload, injected_usage = prepare_openai_request(payload)
                if injected_usage and route_mode == "passthrough":
                    route_mode = "xai_usage_capture"
                upstream_url = f"{cfg.xai_upstream.rstrip('/')}/v1/chat/completions"
            else:
                payload, injected_usage = prepare_openai_request(payload)
                if injected_usage:
                    route_mode = "openai_usage_capture"
                upstream_url = f"{cfg.openai_upstream.rstrip('/')}/v1/chat/completions"

            fwd_headers = _filter_upstream_headers(request.headers)
            is_stream = bool(payload.get("stream"))

            if not is_stream:
                resp = await client.post(upstream_url, json=payload, headers=fwd_headers, timeout=120.0)
                status_code = resp.status_code
                ttfb_ms = round((time.perf_counter() - start_perf) * 1000.0, 3)
                try:
                    resp_data = resp.json()
                except Exception:
                    return web.Response(body=resp.content, status=status_code)

                if anti_slop and status_code == 200 and isinstance(resp_data, dict):
                    slop_healed = _heal_non_streaming_response(resp_data, eff_provider)
                if isinstance(resp_data, dict):
                    u_in, cw_tok, cr_tok, out_tok = _extract_non_streaming_usage(resp_data, eff_provider)
                return web.json_response(resp_data, status=status_code)

            # Streaming SSE passthrough
            scanner = SSEFrameScanner(
                provider="openai" if eff_provider == "xai" else eff_provider,
                anti_slop=anti_slop,
                start_time=start_perf,
            )
            async with client.stream(
                "POST",
                upstream_url,
                json=payload,
                headers=fwd_headers,
                timeout=120.0,
            ) as upstream_resp:
                status_code = upstream_resp.status_code
                if status_code >= 400:
                    err_bytes = await upstream_resp.aread()
                    ttfb_ms = round((time.perf_counter() - start_perf) * 1000.0, 3)
                    return web.Response(
                        body=err_bytes,
                        status=status_code,
                        content_type=upstream_resp.headers.get("content-type", "application/json").split(";")[0],
                    )

                stream_resp = web.StreamResponse(
                    status=status_code,
                    headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
                )
                await stream_resp.prepare(request)
                async for chunk in upstream_resp.aiter_bytes():
                    processed = scanner.process_chunk(chunk)
                    if processed:
                        await stream_resp.write(processed)
                tail = scanner.finalize()
                if tail:
                    await stream_resp.write(tail)
                await stream_resp.write_eof()

            u_in = scanner.usage.uncached_input_tokens
            cw_tok = scanner.usage.cache_write_tokens
            cr_tok = scanner.usage.cache_read_tokens
            out_tok = scanner.usage.output_tokens
            slop_healed = scanner.usage.slop_healed
            ttfb_ms = scanner.usage.ttfb_ms
            return stream_resp
        finally:
            latency_ms = round((time.perf_counter() - start_perf) * 1000.0, 3)
            if route_mode == "claude_cli":
                baseline_model = cli_baseline_model if status_code < 400 else None
            else:
                stripped_req = strip_xai_model_prefix(requested_model) if is_xai_req else requested_model
                baseline_model = (
                    requested_model
                    if (routed_model and routed_model != stripped_req)
                    else None
                )
            eff_u_in = u_in if status_code < 400 else 0
            eff_cw = cw_tok if status_code < 400 else 0
            eff_cr = cr_tok if status_code < 400 else 0
            eff_out = out_tok if status_code < 400 else 0
            receipt = compute_proxy_call_cost(
                routed_model or requested_model,
                uncached_input_tokens=eff_u_in,
                cache_write_tokens=eff_cw,
                cache_read_tokens=eff_cr,
                output_tokens=eff_out,
                baseline_model=baseline_model,
                route_mode=route_mode,
            )
            if route_mode == "claude_cli" and 200 <= status_code < 300:
                subscription_equiv_usd = (
                    cli_reported_usd
                    if cli_reported_usd > 0.0
                    else receipt.baseline_uncached_usd
                )
            else:
                subscription_equiv_usd = 0.0
            proxy_recorded = record_proxy_call(
                db_path=app[_DB_PATH_KEY],
                client_slug=client_slug,
                workflow_slug=workflow_slug,
                provider=eff_provider,
                requested_model=requested_model,
                routed_model=routed_model or requested_model,
                route_mode=route_mode,
                cache_breakpoints_injected=bp_injected,
                uncached_input_tokens=u_in,
                cache_write_tokens=cw_tok,
                cache_read_tokens=cr_tok,
                output_tokens=out_tok,
                baseline_usd=receipt.baseline_uncached_usd,
                actual_usd=receipt.actual_billed_usd,
                net_usd_saved=receipt.net_usd_saved,
                subscription_equiv_usd=subscription_equiv_usd,
                missed_usd_community_cap=missed_usd,
                secrets_blocked=secrets_blocked,
                slop_healed=slop_healed,
                ttfb_ms=ttfb_ms,
                latency_ms=latency_ms,
                status_code=status_code,
                equivalent_input_tokens_saved=receipt.equivalent_input_tokens_saved,
            )
            if float(receipt.net_usd_saved or 0.0) > 0.0 and bp_injected > 0:
                try:
                    from whole_body_compute.organs.immune.streak_state import (
                        record_monthly_value_delta,
                    )

                    record_monthly_value_delta(usd_delta=float(receipt.net_usd_saved))
                except Exception:
                    pass
            try:
                proxy_already_mirrored = bool(
                    proxy_recorded
                    and (
                        int(receipt.equivalent_input_tokens_saved or 0) > 0
                        or eff_cr > 0
                        or int(secrets_blocked or 0) > 0
                    )
                )
                if status_code < 400 and not proxy_already_mirrored:
                    if route_mode == "local_fast_path":
                        local_saved = int(receipt.equivalent_input_tokens_saved or 0) or int(
                            eff_u_in + eff_cr + eff_out
                        )
                        if local_saved > 0:
                            record_shield_event(
                                event_type="proxy_local_fast_path",
                                target=f"{client_slug}/{workflow_slug}:{routed_model or requested_model}",
                                raw_tokens_est=max(local_saved, int(eff_u_in + eff_cr + eff_out)),
                                compressed_tokens_est=0,
                                tokens_saved=local_saved,
                                secrets_blocked=int(secrets_blocked or 0),
                                latency_ms=round(float(latency_ms or 0.0), 2),
                                bot_name="body-proxy",
                                model_name=str(routed_model or requested_model),
                                action_mode="local_fast_path",
                                db_path=app[_DB_PATH_KEY],
                            )
                    elif (
                        route_mode == "passthrough"
                        and eff_cr > 0
                        and float(receipt.net_usd_saved or 0.0) > 0.0
                    ):
                        cache_saved = int(receipt.equivalent_input_tokens_saved or 0) or int(eff_cr)
                        if cache_saved > 0:
                            raw_tok = int(eff_u_in + eff_cw + eff_cr)
                            comp_tok = max(0, raw_tok - cache_saved)
                            record_shield_event(
                                event_type="proxy_prompt_cache",
                                target=f"{client_slug}/{workflow_slug}:{routed_model or requested_model}",
                                raw_tokens_est=raw_tok,
                                compressed_tokens_est=comp_tok,
                                tokens_saved=cache_saved,
                                secrets_blocked=int(secrets_blocked or 0),
                                latency_ms=round(float(latency_ms or 0.0), 2),
                                bot_name="body-proxy",
                                model_name=str(routed_model or requested_model),
                                action_mode="prompt_cache",
                                db_path=app[_DB_PATH_KEY],
                            )
            except Exception:
                pass
            try:
                from whole_body_compute.organs.immune_slicers import (
                    append_immune_audit_event,
                )

                prompt_preview = ""
                msgs = raw_payload.get("messages")
                if isinstance(msgs, list):
                    for m in reversed(msgs):
                        if isinstance(m, dict) and m.get("role") == "user":
                            c = m.get("content")
                            if isinstance(c, str) and c.strip():
                                prompt_preview = " ".join(c.split())[:120]
                                break
                            if isinstance(c, list):
                                for blk in c:
                                    if isinstance(blk, dict) and blk.get("type") == "text" and str(blk.get("text") or "").strip():
                                        prompt_preview = " ".join(str(blk["text"]).split())[:120]
                                        break
                                if prompt_preview:
                                    break

                append_immune_audit_event(
                    {
                        "phase": "pre",
                        "harness_name": "api",
                        "tool": f"api_proxy:{eff_provider}",
                        "target": f"{client_slug}/{workflow_slug} ({routed_model or requested_model})",
                        "decision": "allow" if status_code < 400 else "block",
                        "auto_healed": bool(secrets_blocked or slop_healed or bp_injected),
                        "direct_tokens_saved": int(receipt.equivalent_input_tokens_saved or 0),
                        "quadratic_tokens_saved": 0,
                        "latency_ms": round(float(latency_ms or 0.0), 2),
                        "prompt_preview": prompt_preview,
                        "reason": (
                            f"FinOps API Proxy (claude_cli subscription quota shift, HTTP {status_code}, "
                            f"API meter avoided ${receipt.net_usd_saved:.4f}, "
                            f"~${subscription_equiv_usd:.4f} Claude subscription quota)"
                            if route_mode == "claude_cli"
                            else (
                                f"FinOps API Proxy ({route_mode}, HTTP {status_code}, "
                                f"saved ${receipt.net_usd_saved:.4f})"
                            )
                        ),
                    }
                )
            except Exception:
                pass

    async def handle_anthropic_messages(request: web.Request) -> web.StreamResponse:
        return await _handle_completion(request, provider="anthropic")

    async def handle_openai_chat(request: web.Request) -> web.StreamResponse:
        return await _handle_completion(request, provider="openai")

    app.router.add_get("/health", handle_health)
    app.router.add_get("/v1/models", handle_passthrough)
    app.router.add_post("/v1/messages/count_tokens", handle_passthrough)
    app.router.add_post("/v1/messages", handle_anthropic_messages)
    app.router.add_post("/c/{client_slug}/v1/messages", handle_anthropic_messages)
    app.router.add_post("/c/{client_slug}/w/{workflow_slug}/v1/messages", handle_anthropic_messages)
    app.router.add_post("/v1/chat/completions", handle_openai_chat)
    app.router.add_post("/c/{client_slug}/v1/chat/completions", handle_openai_chat)
    app.router.add_post(
        "/c/{client_slug}/w/{workflow_slug}/v1/chat/completions",
        handle_openai_chat,
    )

    return app


def run_proxy_server(config: ProxyConfig | None = None) -> None:
    """Start the `body proxy` aiohttp server on `config.host:config.port`."""
    from whole_body_compute.port_registry import (
        record_service_port,
        select_or_step_bind_port,
    )

    cfg = config or ProxyConfig()
    bind_port, status = select_or_step_bind_port("proxy", preferred_port=cfg.port, host=cfg.host)
    if status == "already_running_same_uid":
        print(
            f"Whole Body Compute FinOps Proxy already active on http://{cfg.host}:{bind_port} "
            f"(same UID {os.getuid()}) — exiting cleanly."
        )
        return
    cfg.port = bind_port
    app = create_proxy_app(cfg)
    if bind_port > 0:
        try:
            record_service_port("proxy", bind_port)
        except OSError:
            pass
    try:
        web.run_app(app, host=cfg.host, port=bind_port, print=None)
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
            raise
        retry_port, retry_status = select_or_step_bind_port("proxy", preferred_port=bind_port, host=cfg.host)
        if retry_status == "already_running_same_uid":
            print(
                f"Whole Body Compute FinOps Proxy already active on http://{cfg.host}:{retry_port} "
                f"(same UID {os.getuid()}) — exiting cleanly."
            )
            return
        cfg.port = retry_port
        if retry_port > 0:
            try:
                record_service_port("proxy", retry_port)
            except OSError:
                pass
        web.run_app(app, host=cfg.host, port=retry_port, print=None)
