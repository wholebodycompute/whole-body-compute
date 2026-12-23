"""Offline subscription and auth-mode attribution for Universal Spend.

Inspects only structural keys and non-secret plan enums from local CLI auth
files and Hermes billing metadata—never reads or returns token/secret values.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_HERMES_SUB_BILLING_MODES: frozenset[str] = frozenset({"subscription_included"})
_HERMES_SUB_BILLING_PROVIDERS: frozenset[str] = frozenset(
    {"claude-subscription-directsdk-experimental"}
)
_LIKELY_SUB_AUTH_MODES: frozenset[str] = frozenset(
    {"oauth_subscription", "cursor_session", "subscription_included"}
)


def _is_testing() -> bool:
    return os.environ.get("WBC_TESTING") == "1"


def _read_json_dict(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except (OSError, ValueError, TypeError):
        return None
    return raw if isinstance(raw, dict) else None


def _resolve_auth_path(
    explicit_path: Path | str | None,
    home_dir: Path | str | None,
    *rel_parts: str,
) -> Path | None:
    if explicit_path is not None:
        return Path(explicit_path)
    if home_dir is not None:
        return Path(home_dir).joinpath(*rel_parts)
    if _is_testing():
        return None
    return Path.home().joinpath(*rel_parts)


def detect_hermes_subscription_spend(
    threads: list[dict[str, Any]],
    model_usage_by_id: Mapping[str, dict[str, Any]] | None = None,
) -> float:
    """Sum API-equiv USD for Hermes rows marked as subscription-included."""
    total = 0.0
    mu_map = model_usage_by_id or {}
    for th in threads:
        h_key = str(th.get("harness") or "").strip().lower()
        if h_key not in ("hermes", "hermes_agent"):
            continue
        session_mu = (
            th.get("_model_usage")
            or th.get("model_usage")
            or mu_map.get(str(th.get("conv_id") or ""))
        )
        if isinstance(session_mu, dict) and session_mu:
            for mu in session_mu.values():
                if not isinstance(mu, dict):
                    continue
                b_mode = str(mu.get("billing_mode") or "").strip().lower()
                b_prov = str(mu.get("billing_provider") or "").strip().lower()
                if b_mode in _HERMES_SUB_BILLING_MODES or b_prov in _HERMES_SUB_BILLING_PROVIDERS:
                    total += max(0.0, float(mu.get("spend_usd") or 0.0))
        else:
            b_mode = str(th.get("billing_mode") or "").strip().lower()
            b_prov = str(th.get("billing_provider") or "").strip().lower()
            if b_mode in _HERMES_SUB_BILLING_MODES or b_prov in _HERMES_SUB_BILLING_PROVIDERS:
                total += max(
                    0.0,
                    float(th.get("exact_api_spend_usd") or th.get("estimated_spend_usd") or 0.0),
                )
    return round(total, 4)


def detect_local_auth_modes(
    *,
    home_dir: Path | str | None = None,
    claude_creds_path: Path | str | None = None,
    codex_auth_path: Path | str | None = None,
    grok_auth_path: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    hermes_sub_included_usd: float = 0.0,
) -> dict[str, str]:
    """Detect non-secret auth modes for local harnesses without reading tokens."""
    modes: dict[str, str] = {}

    claude_path = _resolve_auth_path(claude_creds_path, home_dir, ".claude", ".credentials.json")
    claude_data = _read_json_dict(claude_path)
    if claude_data is not None:
        oauth = claude_data.get("claudeAiOauth")
        if isinstance(oauth, dict) and (oauth.get("subscriptionType") or oauth.get("rateLimitTier")):
            modes["claude_code"] = "oauth_subscription"

    codex_path = _resolve_auth_path(codex_auth_path, home_dir, ".codex", "auth.json")
    codex_data = _read_json_dict(codex_path)
    if codex_data is not None:
        auth_mode = str(codex_data.get("auth_mode") or "").strip().lower()
        if auth_mode == "chatgpt":
            modes["codex"] = "oauth_subscription"
        elif auth_mode in ("apikey", "api_key"):
            modes["codex"] = "apikey"

    grok_path = _resolve_auth_path(grok_auth_path, home_dir, ".grok", "auth.json")
    grok_data = _read_json_dict(grok_path)
    if grok_data is not None and "cursor::session" in grok_data and grok_data.get("cursor::session"):
        modes["grok_bot"] = "cursor_session"
    else:
        env_map = env if env is not None else ({} if _is_testing() else os.environ)
        if env_map.get("XAI_API_KEY"):
            modes["grok_bot"] = "apikey"

    if hermes_sub_included_usd > 0.0:
        modes["hermes"] = "subscription_included"

    return modes


def compute_subscription_attribution(
    *,
    by_agent_api_equiv: Mapping[str, float],
    covered_harnesses: set[str] | frozenset[str],
    covered_providers: set[str] | frozenset[str],
    metered_api_usd: float,
    resolve_pool_fn: Any,
    threads: list[dict[str, Any]] | None = None,
    model_usage_by_id: Mapping[str, dict[str, Any]] | None = None,
    home_dir: Path | str | None = None,
    claude_creds_path: Path | str | None = None,
    codex_auth_path: Path | str | None = None,
    grok_auth_path: Path | str | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Compute conservative subscription-likely coverage without altering billed cash."""
    hermes_sub_usd = detect_hermes_subscription_spend(
        threads or [],
        model_usage_by_id=model_usage_by_id,
    )
    detected_auth_modes = detect_local_auth_modes(
        home_dir=home_dir,
        claude_creds_path=claude_creds_path,
        codex_auth_path=codex_auth_path,
        grok_auth_path=grok_auth_path,
        env=env,
        hermes_sub_included_usd=hermes_sub_usd,
    )

    covered_norm = {str(h).strip().lower() for h in covered_harnesses}
    prov_norm = {str(p).strip().lower() for p in covered_providers}

    auth_sources: dict[str, str] = {}
    likely_covered_usd = 0.0

    for agent_key, raw_usd in by_agent_api_equiv.items():
        if agent_key in ("local_metal", "body_proxy", "provider_api"):
            continue
        val = max(0.0, float(raw_usd or 0.0))
        norm = str(agent_key or "").strip().lower()
        pool = str(resolve_pool_fn(norm) or "").strip().lower()
        is_configured = (norm in covered_norm) or (bool(pool) and pool in prov_norm)

        if is_configured:
            auth_sources[norm] = "configured"
            continue

        if norm in ("hermes", "hermes_agent"):
            if hermes_sub_usd > 0.0:
                likely_covered_usd += min(val, hermes_sub_usd)
                auth_sources[norm] = "detected"
            continue

        mode = detected_auth_modes.get(norm)
        if mode in _LIKELY_SUB_AUTH_MODES and val > 0.0:
            likely_covered_usd += val
            auth_sources[norm] = "detected"
        elif mode == "apikey":
            auth_sources[norm] = "detected"

    likely_rounded = round(min(max(0.0, float(metered_api_usd or 0.0)), likely_covered_usd), 2)
    verified_metered = round(max(0.0, float(metered_api_usd or 0.0) - likely_rounded), 2)

    return {
        "detected_auth_modes": detected_auth_modes,
        "auth_sources": auth_sources,
        "subscription_likely_covered_usd": likely_rounded,
        "verified_metered_api_usd": verified_metered,
    }
