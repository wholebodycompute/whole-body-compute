"""Open-Core Universal AI Spend Collector, Provider Usage Connectors & Dual-Metric Accounting.

Aggregates AI compute spend & local offload value across:
1. 10+ coding harnesses (`finops_audit.audit_historical_spend`)
2. Claude Desktop local logs/MCP & local Apple Silicon Metal offload (`:9379` / `:8080`, `$0.00` cash)
3. `body proxy` (`proxy_finops_ledger`)
4. Optional read-only Provider Usage API connectors (`anthropic`, `openai`, `openrouter`)
   with Keychain / `0600` local key storage and proxy-vs-API deduplication
5. User subscription plan registry (`subscriptions.json`) for Dual-Metric accounting
   (`API-Equivalent Compute Value ($)` vs `Actual Cash Billed ($)` + Quota Runway).

100% Free Open-Core module - zero dependencies on Pro-only modules.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import (
    wbc_bool_env,
    wbc_is_testing,
    wbc_path_env,
    wbc_str_env,
)
from whole_body_compute.core.sqlite_db import connect_sqlite
from whole_body_compute.finops.finops_audit import audit_historical_spend
from whole_body_compute.finops.shield import (
    _lookup_model_rate,
    get_default_shield_db_path,
    get_shield_savings_summary,
)
from whole_body_compute.organs.immune_scorecard import get_immune_pre_post_scorecard
from whole_body_compute.proxy.pricing import lookup_proxy_model_pricing

logger = logging.getLogger(__name__)

SUPPORTED_PROVIDERS: tuple[str, ...] = ("anthropic", "openai", "openrouter")
KEYCHAIN_SERVICE_NAME = "com.wholebodycompute.provider-usage"
CACHE_TTL_SECONDS = 30.0

_CACHE_LOCK = threading.Lock()
_SPEND_REPORT_CACHE: dict[tuple[Any, ...], tuple[float, dict[str, Any]]] = {}
_LAST_GOOD_SPEND_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_SPEND_IN_FLIGHT: set[tuple[Any, ...]] = set()
_SPEND_EVENTS: dict[tuple[Any, ...], threading.Event] = {}
_SPEND_WAIT_TIMEOUT_SEC = 18.0

_LOCAL_SHIELD_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "local_metal_scout",
        "local_scout",
        "local_implement",
        "local_metal_implement",
        "local_edit_offload",
        "local_dev_offload",
        "body_eyes",
        "eyes_foveal_dom",
        "screen_local_digest",
        "body_hands",
        "hands_ax_act",
        "hands_tactile",
        "hands_apfs_sandbox",
    }
)

GOOGLE_ULTRA_EXTERNAL_PILOT_POOL_ID = "google_ultra_external_pilot"
EXTERNAL_PILOT_HARNESSES: frozenset[str] = frozenset(
    {"opencode", "pi", "omp", "hermes", "hermes_agent", "openclaw", "amp", "fx"}
)

_HARNESS_PROVIDER_MAP: dict[str, str] = {
    "claude_code": "anthropic",
    "claude_desktop": "anthropic",
    "claude_chat": "anthropic",
    "antigravity": "google",
    "gemini_cli": "google",
    "opencode": GOOGLE_ULTRA_EXTERNAL_PILOT_POOL_ID,
    "pi": GOOGLE_ULTRA_EXTERNAL_PILOT_POOL_ID,
    "omp": GOOGLE_ULTRA_EXTERNAL_PILOT_POOL_ID,
    "hermes": GOOGLE_ULTRA_EXTERNAL_PILOT_POOL_ID,
    "hermes_agent": GOOGLE_ULTRA_EXTERNAL_PILOT_POOL_ID,
    "openclaw": GOOGLE_ULTRA_EXTERNAL_PILOT_POOL_ID,
    "amp": GOOGLE_ULTRA_EXTERNAL_PILOT_POOL_ID,
    "fx": GOOGLE_ULTRA_EXTERNAL_PILOT_POOL_ID,
    "cursor": "cursor",
    "codex": "openai",
    "windsurf": "windsurf",
    "cline_roo": "anthropic",
    "goose": "anthropic",
    "aider": "anthropic",
    "continue_dev": "anthropic",
    "zed": "zed",
    "grok_bot": "xai",
    "grok_build": "xai",
}


def resolve_harness_quota_pool(harness: str) -> str:
    """Resolve canonical quota pool ID for a harness, isolating external pilot harnesses."""
    norm = str(harness or "").strip().lower().replace("-", "_").replace(" ", "_")
    if norm in EXTERNAL_PILOT_HARNESSES:
        return GOOGLE_ULTRA_EXTERNAL_PILOT_POOL_ID
    return _HARNESS_PROVIDER_MAP.get(norm, "") or norm


def resolve_model_provider_pool(
    model: str,
    *,
    billing_provider: str | None = None,
    is_local: bool = False,
) -> str:
    """Attribute a model/provider usage entry to its underlying provider pool."""
    if is_local:
        return "local_metal"
    prov = str(billing_provider or "").strip().lower()
    if prov in ("custom", "ollama", "lmstudio", "llamacpp", "vllm", "mlx", "local"):
        return "local_metal"

    low = str(model or "").strip().lower()
    if any(
        low.startswith(p) or f"/{p}" in low
        for p in ("qwen", "llama", "gemma", "mlx", "local", "body-coder", "voicefi-", "custom/")
    ):
        return "local_metal"

    if prov in ("nous", "nousresearch", "nous-research"):
        return "nous"
    if prov in ("openai", "openai-codex"):
        return "openai"
    if prov == "anthropic":
        return "anthropic"
    if prov == "xai":
        return "xai"
    if prov in ("google", "gemini"):
        return "google"

    if any(k in low for k in ("claude", "sonnet", "opus", "haiku")):
        return "anthropic"
    if any(k in low for k in ("grok", "xai/")):
        return "xai"
    if any(k in low for k in ("gemini", "google/")):
        return "google"
    if any(k in low for k in ("nous/", "nous-")):
        return "nous"
    if any(k in low for k in ("gpt-", "o1", "o3", "o4", "codex", "openai/")):
        return "openai"
    return prov or "openai"

_PROVIDER_ENDPOINTS: dict[str, dict[str, str]] = {
    "anthropic": {
        "usage_url": "https://api.anthropic.com/v1/organizations/usage_report/messages",
    },
    "openai": {
        "costs_url": "https://api.openai.com/v1/organization/costs",
    },
    "openrouter": {
        "auth_url": "https://openrouter.ai/api/v1/auth/key",
        "activity_url": "https://openrouter.ai/api/v1/activity",
    },
}

_HARNESS_ENV_OVERRIDES: tuple[str, ...] = (
    "AGY_BRAIN_DIR",
    "ANTIGRAVITY_BRAIN_DIR",
    "CLAUDE_CODE_DIR",
    "GOOSE_SESSIONS_DB",
    "CURSOR_STORAGE_DIR",
    "CODEX_SESSIONS_DIR",
    "CODEX_HOME",
    "CLINE_STORAGE_DIR",
    "WINDSURF_STORAGE_DIR",
    "AIDER_HISTORY_PATH",
    "CONTINUE_SESSIONS_DIR",
    "ZED_THREADS_DIR",
    "GEMINI_CLI_DIR",
    "GROK_BOT_DIR",
    "GROKBOT_DIR",
    "GROK_BUILD_DIR",
    "WBC_GROK_BUILD_DIR",
    "HERMES_HOME",
    "WBC_HERMES_DIR",
)


def _is_testing_env() -> bool:
    """Return True when executing under pytest or WBC/VoiceFi isolated test mode."""
    return wbc_is_testing(include_pytest=True)


def resolve_wbc_finops_dir(data_dir: Path | str | None = None) -> Path:
    """Resolve the FinOps state directory with test-mode isolation."""
    if data_dir is not None:
        return Path(data_dir).expanduser()
    env_dir = wbc_path_env("WBC_DATA_DIR")
    if env_dir is not None:
        return env_dir
    if _is_testing_env():
        return Path(tempfile.gettempdir()) / f"wbc_test_finops_{os.getuid()}"
    return Path.home() / ".whole_body_compute"


def resolve_finops_db_path(db_path: Path | str | None = None) -> Path:
    """Resolve `finops_ledger.db` path, honoring env overrides and test isolation."""
    if db_path is not None:
        return Path(db_path).expanduser()
    env_db = wbc_path_env("WBC_FINOPS_DB_PATH")
    if env_db is not None:
        return env_db
    return resolve_wbc_finops_dir() / "finops_ledger.db"


def resolve_subscriptions_path(path: Path | str | None = None) -> Path:
    """Resolve `subscriptions.json` path, honoring env overrides and test isolation."""
    if path is not None:
        return Path(path).expanduser()
    env_subs = wbc_path_env("WBC_SUBSCRIPTIONS_PATH")
    if env_subs is not None:
        return env_subs
    return resolve_wbc_finops_dir() / "subscriptions.json"


def _resolve_shield_db_path(shield_db_path: Path | str | None = None) -> Path:
    """Resolve the shield SQLite DB path safely across prod and isolated tests."""
    if shield_db_path is not None:
        return Path(shield_db_path).expanduser()
    env_shield = wbc_path_env("WBC_SHIELD_DB_PATH")
    if env_shield is not None:
        return env_shield
    if _is_testing_env():
        env_data = wbc_path_env("WBC_DATA_DIR")
        if env_data is not None:
            cand = env_data / "dot_memory.db"
            if cand.is_file():
                return cand
    return get_default_shield_db_path()


def clear_universal_spend_cache() -> None:
    """Clear the 30s in-memory universal spend cache."""
    with _CACHE_LOCK:
        _SPEND_REPORT_CACHE.clear()
        _LAST_GOOD_SPEND_CACHE.clear()


def _parse_window(window: str | int | None) -> tuple[str, int, float | None]:
    """Normalize window (`today`, `24h`, `7d`, `30d`, `all`, or int days) into `(label, days, since_ts)`."""
    now = time.time()
    if isinstance(window, int):
        days = max(1, int(window))
        return f"{days}d", days, now - days * 86400.0
    raw = str(window or "30d").strip().lower()
    if raw in ("all", "lifetime"):
        return "all", 365, None
    if raw in ("today", "1d-local", "day"):
        local_midnight = (
            datetime.datetime.fromtimestamp(now)
            .astimezone()
            .replace(hour=0, minute=0, second=0, microsecond=0)
            .timestamp()
        )
        return "today", 1, local_midnight
    if raw in ("24h", "1d"):
        return raw, 1, now - 86400.0
    m = re.fullmatch(r"(\d+)\s*d", raw)
    if m:
        days = max(1, int(m.group(1)))
        return f"{days}d", days, now - days * 86400.0
    m_h = re.fullmatch(r"(\d+)\s*h", raw)
    if m_h:
        hours = max(1, int(m_h.group(1)))
        days = max(1, int((hours + 23) // 24))
        return f"{hours}h", days, now - hours * 3600.0
    return "30d", 30, now - 30 * 86400.0


def _parse_timestamp_any(val: Any) -> float | None:
    """Parse epoch float/int, ISO-8601 string, or `%Y-%m-%d %H:%M` into UTC epoch seconds."""
    if val is None or val == "":
        return None
    if isinstance(val, (int, float)):
        num = float(val)
        if num > 1e11:
            num /= 1000.0
        return num if num > 0 else None
    text = str(val).strip()
    if not text:
        return None
    try:
        num = float(text)
        if num > 1e11:
            num /= 1000.0
        return num if num > 0 else None
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            dt = datetime.datetime.strptime(text, fmt).replace(tzinfo=datetime.timezone.utc)
            return dt.timestamp()
        except ValueError:
            continue
    try:
        norm = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
        dt = datetime.datetime.fromisoformat(norm)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def _utc_iso(ts: float | None = None) -> str:
    """Format epoch seconds as UTC ISO-8601."""
    val = time.time() if ts is None else float(ts)
    return datetime.datetime.fromtimestamp(val, tz=datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def _utc_day(ts: float) -> str:
    """Format epoch seconds as `YYYY-MM-DD` UTC."""
    return datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc).strftime("%Y-%m-%d")


def _utc_hour(ts: float) -> str:
    """Format epoch seconds as `YYYY-MM-DDTHH` UTC."""
    return datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H")


def normalize_model_family(model: str | None) -> str:
    """Normalize provider-specific model IDs into canonical family slugs for deduplication."""
    raw = str(model or "").strip().lower()
    if not raw:
        return "unknown"
    if "/" in raw:
        raw = raw.rsplit("/", 1)[-1]
    raw = re.sub(r"-\d{8}$", "", raw)
    raw = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", raw)
    if "opus" in raw:
        return "claude-opus"
    if "sonnet" in raw:
        return "claude-sonnet"
    if "haiku" in raw:
        return "claude-haiku"
    if raw.startswith("gpt-4o-mini"):
        return "gpt-4o-mini"
    if raw.startswith("gpt-4o"):
        return "gpt-4o"
    if raw.startswith("gpt-4.1-mini"):
        return "gpt-4.1-mini"
    if raw.startswith("gpt-4.1-nano"):
        return "gpt-4.1-nano"
    if raw.startswith("gpt-4.1"):
        return "gpt-4.1"
    if raw.startswith("gpt-5"):
        return "gpt-5"
    if raw.startswith("o3-mini"):
        return "o3-mini"
    if raw.startswith("o4-mini"):
        return "o4-mini"
    if raw.startswith("o3"):
        return "o3"
    if "grok-4" in raw and "fast" in raw:
        return "grok-4-fast"
    if "grok-4" in raw:
        return "grok-4"
    if "grok-3" in raw:
        return "grok-3"
    if "gemini" in raw:
        return "gemini"
    return raw


def _mask_api_key(api_key: str) -> str:
    """Return a safe masked preview (e.g. `sk-ant-...9f2a`) without leaking secrets."""
    clean = (api_key or "").strip()
    if not clean:
        return ""
    if len(clean) >= 12:
        return f"{clean[:7]}...{clean[-4:]}"
    if len(clean) >= 6:
        return f"{clean[:2]}...{clean[-2:]}"
    return "****"


def _write_private_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON with restrictive `0o700` dir and `0o600` file permissions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _use_macos_keychain() -> bool:
    """Return True on Darwin outside isolated test sandboxes."""
    return (
        sys.platform == "darwin"
        and not _is_testing_env()
        and not wbc_bool_env("WBC_FINOPS_DISABLE_KEYCHAIN")
    )


def _keychain_set(provider: str, api_key: str) -> bool:
    """Store provider API key in macOS Keychain (`com.wholebodycompute.provider-usage`)."""
    if not _use_macos_keychain():
        return False
    try:
        proc = subprocess.run(
            [
                "security",
                "add-generic-password",
                "-U",
                "-s",
                KEYCHAIN_SERVICE_NAME,
                "-a",
                provider,
                "-w",
                api_key,
            ],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("Keychain store skipped for %s: %s", provider, exc)
        return False


def _keychain_get(provider: str) -> str | None:
    """Retrieve provider API key from macOS Keychain if available."""
    if not _use_macos_keychain():
        return None
    try:
        proc = subprocess.run(
            [
                "security",
                "find-generic-password",
                "-s",
                KEYCHAIN_SERVICE_NAME,
                "-a",
                provider,
                "-w",
            ],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        if proc.returncode == 0:
            val = proc.stdout.strip()
            return val or None
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("Keychain read skipped for %s: %s", provider, exc)
    return None


def _keychain_delete(provider: str) -> bool:
    """Delete provider API key from macOS Keychain if present."""
    if not _use_macos_keychain():
        return False
    try:
        proc = subprocess.run(
            [
                "security",
                "delete-generic-password",
                "-s",
                KEYCHAIN_SERVICE_NAME,
                "-a",
                provider,
            ],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("Keychain delete skipped for %s: %s", provider, exc)
        return False


def _keys_file_path(config_dir: Path | str | None = None) -> Path:
    return resolve_wbc_finops_dir(config_dir) / "provider_usage_keys.json"


def _provider_cache_path(config_dir: Path | str | None = None) -> Path:
    return resolve_wbc_finops_dir(config_dir) / "provider_usage_cache.json"


def _load_file_keys(config_dir: Path | str | None = None) -> dict[str, str]:
    path = _keys_file_path(config_dir)
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        keys = raw.get("keys") if isinstance(raw, dict) else {}
        if isinstance(keys, dict):
            return {
                str(k).lower(): str(v).strip()
                for k, v in keys.items()
                if str(v).strip()
            }
    except (OSError, ValueError) as exc:
        logger.debug("Failed to read provider keys file: %s", exc)
    return {}


def _load_provider_cache(config_dir: Path | str | None = None) -> dict[str, Any]:
    path = _provider_cache_path(config_dir)
    if not path.is_file():
        return {"providers": {}, "buckets": []}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {
                "providers": dict(raw.get("providers") or {}),
                "buckets": list(raw.get("buckets") or []),
            }
    except (OSError, ValueError) as exc:
        logger.debug("Failed to load provider usage cache: %s", exc)
    return {"providers": {}, "buckets": []}


def _save_provider_cache(payload: dict[str, Any], config_dir: Path | str | None = None) -> None:
    _write_private_json(_provider_cache_path(config_dir), payload)


def _resolve_provider_key(
    provider: str,
    config_dir: Path | str | None = None,
    *,
    provider_meta: dict[str, Any] | None = None,
) -> tuple[str | None, str]:
    """Return `(raw_key, storage_kind)` without exposing raw keys in status payloads."""
    p = provider.strip().lower()
    if p not in SUPPORTED_PROVIDERS:
        raise ValueError(f"Unsupported provider '{provider}'. Expected one of {SUPPORTED_PROVIDERS}.")
    meta = provider_meta
    if meta is None:
        cache = _load_provider_cache(config_dir)
        raw_meta = (cache.get("providers") or {}).get(p)
        meta = raw_meta if isinstance(raw_meta, dict) else {}

    # Never invoke macOS `security` CLI in background daemons unless local metadata confirms
    # the user explicitly saved a Keychain-backed key for this provider.
    if bool(meta.get("key_configured")) and str(meta.get("storage") or "keychain") == "keychain":
        kc_val = _keychain_get(p)
        if kc_val:
            return kc_val, "keychain"

    file_keys = _load_file_keys(config_dir)
    f_val = file_keys.get(p)
    if f_val:
        return f_val, "file"
    return None, "none"


def set_provider_usage_key(
    provider: str,
    api_key: str,
    config_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Store a read-only Provider Usage API key in Keychain (or `0600` JSON fallback)."""
    p = provider.strip().lower()
    if p not in SUPPORTED_PROVIDERS:
        raise ValueError(f"Unsupported provider '{provider}'. Expected one of {SUPPORTED_PROVIDERS}.")
    clean_key = (api_key or "").strip()
    if not clean_key:
        raise ValueError("Provider API key cannot be empty.")

    stored_kc = _keychain_set(p, clean_key)
    storage = "keychain"
    if not stored_kc:
        keys = _load_file_keys(config_dir)
        keys[p] = clean_key
        _write_private_json(_keys_file_path(config_dir), {"keys": keys})
        storage = "file"

    cache = _load_provider_cache(config_dir)
    prov_entry = cache["providers"].get(p)
    if not isinstance(prov_entry, dict):
        prov_entry = {}
    prov_entry["key_configured"] = True
    prov_entry["storage"] = storage
    cache["providers"][p] = prov_entry
    _save_provider_cache(cache, config_dir=config_dir)

    clear_universal_spend_cache()
    return {
        "provider": p,
        "configured": True,
        "masked_key": _mask_api_key(clean_key),
        "storage": storage,
    }


def remove_provider_usage_key(
    provider: str,
    config_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Remove stored Provider Usage API credentials and cached sync state for `provider`."""
    p = provider.strip().lower()
    if p not in SUPPORTED_PROVIDERS:
        raise ValueError(f"Unsupported provider '{provider}'. Expected one of {SUPPORTED_PROVIDERS}.")

    cache = _load_provider_cache(config_dir)
    prov_meta = (cache.get("providers") or {}).get(p)
    has_kc_meta = (
        isinstance(prov_meta, dict)
        and bool(prov_meta.get("key_configured"))
        and str(prov_meta.get("storage") or "") == "keychain"
    )
    removed_kc = _keychain_delete(p) if has_kc_meta else False
    keys = _load_file_keys(config_dir)
    removed_file = p in keys
    if removed_file:
        keys.pop(p, None)
        _write_private_json(_keys_file_path(config_dir), {"keys": keys})

    cache["providers"].pop(p, None)
    cache["buckets"] = [b for b in cache.get("buckets", []) if b.get("provider") != p]
    _save_provider_cache(cache, config_dir=config_dir)
    clear_universal_spend_cache()
    return {
        "provider": p,
        "configured": False,
        "removed": bool(removed_kc or removed_file),
    }


def get_provider_connectors_status(
    config_dir: Path | str | None = None,
) -> dict[str, dict[str, Any]]:
    """Return masked status for each supported Provider Usage API connector."""
    cache = _load_provider_cache(config_dir)
    prov_meta = cache.get("providers") or {}
    status: dict[str, dict[str, Any]] = {}
    for p in SUPPORTED_PROVIDERS:
        meta = prov_meta.get(p) if isinstance(prov_meta.get(p), dict) else {}
        raw_key, storage = _resolve_provider_key(p, config_dir=config_dir, provider_meta=meta)
        status[p] = {
            "provider": p,
            "configured": bool(raw_key),
            "masked_key": _mask_api_key(raw_key) if raw_key else None,
            "storage": storage,
            "last_synced_at": meta.get("last_synced_at"),
            "last_error": meta.get("last_error"),
            "bucket_count": int(meta.get("bucket_count", 0) or 0),
        }
    return status


def _http_get_json(
    url: str,
    headers: dict[str, str],
    transport: Callable[..., Any] | None = None,
) -> Any:
    """Perform a read-only GET JSON request via injectable `transport` or `urllib.request`."""
    if transport is not None:
        resp = transport(url, headers)
        if isinstance(resp, (dict, list)):
            return resp
        if isinstance(resp, bytes):
            return json.loads(resp.decode("utf-8"))
        if isinstance(resp, str):
            return json.loads(resp)
        if hasattr(resp, "read"):
            raw = resp.read()
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            return json.loads(raw)
        return resp

    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _bucket_key_from_ts(ts: float | None, raw_date: str | None = None) -> str:
    """Return `YYYY-MM-DDTHH` when hour precision is present, else `YYYY-MM-DD`."""
    if raw_date:
        s = str(raw_date).strip()
        if len(s) >= 13 and "T" in s:
            return s[:13]
        if len(s) >= 10:
            return s[:10]
    if ts is not None and ts > 0:
        return _utc_day(ts)
    return _utc_day(time.time())


def _parse_anthropic_usage_payload(payload: Any) -> list[dict[str, Any]]:
    """Parse `/v1/organizations/usage_report/messages` payload into normalized buckets."""
    buckets: list[dict[str, Any]] = []
    if not isinstance(payload, dict):
        return buckets
    data_list = payload.get("data") or payload.get("buckets") or []
    for item in data_list:
        if not isinstance(item, dict):
            continue
        start_raw = item.get("starting_at") or item.get("start_time") or item.get("date")
        ts = _parse_timestamp_any(start_raw) or time.time()
        b_key = _bucket_key_from_ts(ts, str(start_raw) if start_raw else None)
        results = item.get("results") if isinstance(item.get("results"), list) else [item]
        for r in results:
            if not isinstance(r, dict):
                continue
            model = str(r.get("model") or r.get("model_id") or "claude-sonnet-4-5")
            u_in = max(0, int(r.get("uncached_input_tokens") or r.get("input_tokens") or 0))
            cr = max(0, int(r.get("cache_read_input_tokens") or r.get("cache_read_tokens") or 0))
            cc_node = r.get("cache_creation") if isinstance(r.get("cache_creation"), dict) else {}
            cw = max(
                0,
                int(
                    r.get("cache_creation_input_tokens")
                    or cc_node.get("ephemeral_5m_input_tokens")
                    or 0
                ),
            )
            out = max(0, int(r.get("output_tokens") or 0))
            in_p, cw_p, cr_p, out_p = lookup_proxy_model_pricing(model)
            modeled_usd = (
                (u_in / 1_000_000.0) * in_p
                + (cw / 1_000_000.0) * cw_p
                + (cr / 1_000_000.0) * cr_p
                + (out / 1_000_000.0) * out_p
            )
            raw_usd = float(r.get("cost_usd") or r.get("amount_usd") or modeled_usd)
            buckets.append(
                {
                    "provider": "anthropic",
                    "model": model,
                    "model_family": normalize_model_family(model),
                    "bucket_key": b_key,
                    "timestamp": ts,
                    "input_tokens": u_in,
                    "cache_write_tokens": cw,
                    "cache_read_tokens": cr,
                    "output_tokens": out,
                    "total_tokens": u_in + cw + cr + out,
                    "raw_usd": round(raw_usd, 6),
                }
            )
    return buckets


def _parse_openai_costs_payload(payload: Any) -> list[dict[str, Any]]:
    """Parse `/v1/organization/costs` payload into normalized buckets."""
    buckets: list[dict[str, Any]] = []
    if not isinstance(payload, dict):
        return buckets
    data_list = payload.get("data") or []
    for item in data_list:
        if not isinstance(item, dict):
            continue
        start_raw = item.get("start_time") or item.get("starting_at") or item.get("date")
        ts = _parse_timestamp_any(start_raw) or time.time()
        b_key = _bucket_key_from_ts(ts, str(start_raw) if isinstance(start_raw, str) else None)
        results = item.get("results") if isinstance(item.get("results"), list) else [item]
        for r in results:
            if not isinstance(r, dict):
                continue
            amt_node = r.get("amount")
            if isinstance(amt_node, dict):
                raw_usd = float(amt_node.get("value") or 0.0)
            else:
                raw_usd = float(r.get("cost_usd") or r.get("amount_usd") or amt_node or 0.0)
            model = str(r.get("model") or r.get("line_item") or "gpt-4o")
            in_tok = max(0, int(r.get("input_tokens") or 0))
            out_tok = max(0, int(r.get("output_tokens") or 0))
            buckets.append(
                {
                    "provider": "openai",
                    "model": model,
                    "model_family": normalize_model_family(model),
                    "bucket_key": b_key,
                    "timestamp": ts,
                    "input_tokens": in_tok,
                    "cache_write_tokens": 0,
                    "cache_read_tokens": 0,
                    "output_tokens": out_tok,
                    "total_tokens": in_tok + out_tok,
                    "raw_usd": round(max(0.0, raw_usd), 6),
                }
            )
    return buckets


def _parse_openrouter_payload(
    auth_payload: Any,
    activity_payload: Any,
) -> list[dict[str, Any]]:
    """Parse OpenRouter `/api/v1/auth/key` and `/api/v1/activity` payloads."""
    buckets: list[dict[str, Any]] = []
    act_rows = (
        activity_payload.get("data")
        if isinstance(activity_payload, dict)
        else (activity_payload if isinstance(activity_payload, list) else [])
    )
    for r in act_rows or []:
        if not isinstance(r, dict):
            continue
        raw_date = str(r.get("date") or r.get("timestamp") or "")
        ts = _parse_timestamp_any(raw_date) or time.time()
        b_key = _bucket_key_from_ts(ts, raw_date or None)
        model = str(r.get("model") or r.get("model_permaslug") or "openrouter")
        in_tok = max(0, int(r.get("prompt_tokens") or r.get("input_tokens") or 0))
        out_tok = max(0, int(r.get("completion_tokens") or r.get("output_tokens") or 0))
        raw_usd = float(r.get("usage") or r.get("cost_usd") or 0.0)
        buckets.append(
            {
                "provider": "openrouter",
                "model": model,
                "model_family": normalize_model_family(model),
                "bucket_key": b_key,
                "timestamp": ts,
                "input_tokens": in_tok,
                "cache_write_tokens": 0,
                "cache_read_tokens": 0,
                "output_tokens": out_tok,
                "total_tokens": in_tok + out_tok,
                "raw_usd": round(max(0.0, raw_usd), 6),
            }
        )

    if not buckets and isinstance(auth_payload, dict):
        data = auth_payload.get("data") if isinstance(auth_payload.get("data"), dict) else auth_payload
        usage_usd = float(data.get("usage") or 0.0)
        if usage_usd > 0.0:
            now_ts = time.time()
            buckets.append(
                {
                    "provider": "openrouter",
                    "model": "openrouter",
                    "model_family": "openrouter",
                    "bucket_key": _utc_day(now_ts),
                    "timestamp": now_ts,
                    "input_tokens": 0,
                    "cache_write_tokens": 0,
                    "cache_read_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "raw_usd": round(usage_usd, 6),
                }
            )
    return buckets


def sync_provider_usage(
    provider: str | None = None,
    window_days: int = 30,
    transport: Callable[..., Any] | None = None,
    config_dir: Path | str | None = None,
    shield_db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Fetch read-only usage/cost reports from configured Provider Usage APIs."""
    targets = (
        [provider.strip().lower()]
        if provider is not None
        else list(SUPPORTED_PROVIDERS)
    )
    for p in targets:
        if p not in SUPPORTED_PROVIDERS:
            raise ValueError(f"Unsupported provider '{p}'. Expected one of {SUPPORTED_PROVIDERS}.")

    cache = _load_provider_cache(config_dir)
    prov_meta: dict[str, Any] = dict(cache.get("providers") or {})
    existing_buckets: list[dict[str, Any]] = [
        b for b in (cache.get("buckets") or []) if b.get("provider") not in targets
    ]

    now_ts = time.time()
    start_ts = now_ts - max(1, int(window_days)) * 86400.0
    start_iso = _utc_iso(start_ts)
    end_iso = _utc_iso(now_ts)
    synced_providers: dict[str, Any] = {}
    new_buckets: list[dict[str, Any]] = []

    for p in targets:
        meta_p = prov_meta.get(p) if isinstance(prov_meta.get(p), dict) else {}
        raw_key, storage = _resolve_provider_key(p, config_dir=config_dir, provider_meta=meta_p)
        if not raw_key:
            synced_providers[p] = {"configured": False, "synced": False, "buckets": 0}
            continue
        try:
            p_buckets: list[dict[str, Any]] = []
            if p == "anthropic":
                qs = urllib.parse.urlencode(
                    {"starting_at": start_iso, "ending_at": end_iso, "bucket_width": "1d"}
                )
                url = f"{_PROVIDER_ENDPOINTS['anthropic']['usage_url']}?{qs}"
                headers = {
                    "x-api-key": raw_key,
                    "anthropic-version": "2023-06-01",
                    "Accept": "application/json",
                }
                payload = _http_get_json(url, headers, transport=transport)
                p_buckets = _parse_anthropic_usage_payload(payload)
            elif p == "openai":
                qs = urllib.parse.urlencode(
                    {
                        "start_time": int(start_ts),
                        "end_time": int(now_ts),
                        "bucket_width": "1d",
                    }
                )
                url = f"{_PROVIDER_ENDPOINTS['openai']['costs_url']}?{qs}"
                headers = {
                    "Authorization": f"Bearer {raw_key}",
                    "Accept": "application/json",
                }
                payload = _http_get_json(url, headers, transport=transport)
                p_buckets = _parse_openai_costs_payload(payload)
            elif p == "openrouter":
                headers = {
                    "Authorization": f"Bearer {raw_key}",
                    "Accept": "application/json",
                }
                auth_payload = _http_get_json(
                    _PROVIDER_ENDPOINTS["openrouter"]["auth_url"],
                    headers,
                    transport=transport,
                )
                act_payload = _http_get_json(
                    _PROVIDER_ENDPOINTS["openrouter"]["activity_url"],
                    headers,
                    transport=transport,
                )
                p_buckets = _parse_openrouter_payload(auth_payload, act_payload)

            new_buckets.extend(p_buckets)
            prov_meta[p] = {
                "last_synced_at": _utc_iso(now_ts),
                "last_error": None,
                "bucket_count": len(p_buckets),
                "storage": storage,
                "key_configured": True,
            }
            synced_providers[p] = {
                "configured": True,
                "synced": True,
                "buckets": len(p_buckets),
                "raw_usd": round(sum(float(b.get("raw_usd", 0.0)) for b in p_buckets), 4),
            }
        except (urllib.error.URLError, ValueError, RuntimeError, OSError) as exc:
            err_msg = str(exc)
            prov_meta[p] = {
                "last_synced_at": prov_meta.get(p, {}).get("last_synced_at"),
                "last_error": err_msg,
                "bucket_count": 0,
                "storage": storage,
                "key_configured": True,
            }
            synced_providers[p] = {
                "configured": True,
                "synced": False,
                "error": err_msg,
                "buckets": 0,
            }

    all_buckets = existing_buckets + new_buckets
    _save_provider_cache(
        {"providers": prov_meta, "buckets": all_buckets},
        config_dir=config_dir,
    )
    clear_universal_spend_cache()

    proxy_rows = _read_proxy_ledger_rows(shield_db_path=shield_db_path, since_ts=start_ts)
    dedup = deduplicate_proxy_vs_usage_api(all_buckets, proxy_rows)
    return {
        "synced_at": _utc_iso(now_ts),
        "providers": synced_providers,
        "dedup": dedup,
    }


def deduplicate_proxy_vs_usage_api(
    api_buckets: list[dict[str, Any]],
    proxy_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Subtract overlapping `body proxy` traffic from Provider Usage API buckets.

    Matches `(provider, model_family, hour_or_day_bucket)` so proxy-metered traffic is
    never double-counted alongside direct Provider Usage API totals.
    """
    proxy_day_totals: dict[tuple[str, str, str], tuple[float, int]] = {}
    proxy_hour_totals: dict[tuple[str, str, str], tuple[float, int]] = {}

    for row in proxy_rows:
        prov = str(row.get("provider") or "anthropic").strip().lower()
        model = str(row.get("routed_model") or row.get("requested_model") or "").strip()
        fam = normalize_model_family(model)
        ts = _parse_timestamp_any(row.get("timestamp")) or time.time()
        day_b = _utc_day(ts)
        hour_b = _utc_hour(ts)
        usd = max(0.0, float(row.get("actual_usd", 0.0) or 0.0))
        toks = (
            max(0, int(row.get("uncached_input_tokens", 0) or 0))
            + max(0, int(row.get("cache_write_tokens", 0) or 0))
            + max(0, int(row.get("cache_read_tokens", 0) or 0))
            + max(0, int(row.get("output_tokens", 0) or 0))
        )
        d_key = (prov, fam, day_b)
        prev_du, prev_dt = proxy_day_totals.get(d_key, (0.0, 0))
        proxy_day_totals[d_key] = (prev_du + usd, prev_dt + toks)

        h_key = (prov, fam, hour_b)
        prev_hu, prev_ht = proxy_hour_totals.get(h_key, (0.0, 0))
        proxy_hour_totals[h_key] = (prev_hu + usd, prev_ht + toks)

    remaining_day = dict(proxy_day_totals)
    remaining_hour = dict(proxy_hour_totals)

    net_buckets: list[dict[str, Any]] = []
    raw_api_usd = 0.0
    net_api_usd = 0.0
    subtracted_usd = 0.0
    raw_api_tokens = 0
    net_api_tokens = 0
    subtracted_tokens = 0

    for bucket in api_buckets:
        prov = str(bucket.get("provider") or "").strip().lower()
        fam = str(bucket.get("model_family") or normalize_model_family(bucket.get("model")))
        b_key = str(bucket.get("bucket_key") or "").strip()
        if not b_key:
            ts = _parse_timestamp_any(bucket.get("timestamp")) or time.time()
            b_key = _utc_day(ts)

        api_u = max(0.0, float(bucket.get("raw_usd", 0.0) or 0.0))
        api_t = max(
            0,
            int(
                bucket.get("total_tokens")
                or (
                    int(bucket.get("input_tokens", 0) or 0)
                    + int(bucket.get("cache_write_tokens", 0) or 0)
                    + int(bucket.get("cache_read_tokens", 0) or 0)
                    + int(bucket.get("output_tokens", 0) or 0)
                )
            ),
        )
        raw_api_usd += api_u
        raw_api_tokens += api_t

        is_hour = len(b_key) >= 13 and "T" in b_key
        pool = remaining_hour if is_hour else remaining_day
        match_key = (prov, fam, b_key[:13] if is_hour else b_key[:10])
        p_u, p_t = pool.get(match_key, (0.0, 0))

        # Fallback if OpenRouter or aggregate bucket doesn't specify exact model family
        if p_u <= 0.0 and p_t <= 0 and fam in ("unknown", "openrouter"):
            for k_cand in list(pool.keys()):
                if k_cand[0] == prov and k_cand[2] == match_key[2]:
                    cand_u, cand_t = pool[k_cand]
                    used_u = min(api_u, cand_u)
                    used_t = min(api_t, cand_t)
                    pool[k_cand] = (max(0.0, cand_u - used_u), max(0, cand_t - used_t))
                    p_u += used_u
                    p_t += used_t
        else:
            used_u = min(api_u, p_u)
            used_t = min(api_t, p_t)
            if match_key in pool:
                pool[match_key] = (max(0.0, p_u - used_u), max(0, p_t - used_t))
            p_u, p_t = used_u, used_t

        rem_u = max(0.0, api_u - p_u)
        rem_t = max(0, api_t - p_t)
        subtracted_usd += api_u - rem_u
        subtracted_tokens += api_t - rem_t
        net_api_usd += rem_u
        net_api_tokens += rem_t

        nb = dict(bucket)
        nb["net_usd"] = round(rem_u, 6)
        nb["dedup_subtracted_usd"] = round(api_u - rem_u, 6)
        nb["net_tokens"] = rem_t
        nb["dedup_subtracted_tokens"] = api_t - rem_t
        net_buckets.append(nb)

    return {
        "net_buckets": net_buckets,
        "raw_api_usd": round(raw_api_usd, 4),
        "proxy_overlap_subtracted_usd": round(subtracted_usd, 4),
        "net_api_usd": round(net_api_usd, 4),
        "raw_api_tokens": raw_api_tokens,
        "proxy_overlap_subtracted_tokens": subtracted_tokens,
        "net_api_tokens": net_api_tokens,
    }


def _plan_effective_pool(plan: dict[str, Any]) -> str:
    """Resolve the quota pool ID for a subscription plan without merging pilot and Antigravity pools."""
    raw_pool = str(plan.get("quota_pool") or plan.get("plan_pool_id") or "").strip().lower()
    if raw_pool:
        return raw_pool
    plan_id = str(plan.get("id") or "").strip().lower()
    prov = str(plan.get("provider") or "other").strip().lower()
    if (
        plan_id == GOOGLE_ULTRA_EXTERNAL_PILOT_POOL_ID
        or prov == GOOGLE_ULTRA_EXTERNAL_PILOT_POOL_ID
    ):
        return GOOGLE_ULTRA_EXTERNAL_PILOT_POOL_ID
    raw_h = plan.get("harnesses") or []
    harnesses = (
        [str(h).strip().lower() for h in raw_h if str(h).strip()]
        if isinstance(raw_h, list)
        else []
    )
    if harnesses and all(
        h.replace("-", "_").replace(" ", "_") in EXTERNAL_PILOT_HARNESSES
        for h in harnesses
    ):
        return GOOGLE_ULTRA_EXTERNAL_PILOT_POOL_ID
    return prov if prov and prov != "other" else plan_id


def _normalize_subscription_plan(raw: dict[str, Any], idx: int = 0) -> dict[str, Any]:
    """Normalize a user subscription plan dict into canonical schema."""
    name = str(raw.get("name") or raw.get("id") or f"Plan {idx + 1}").strip()
    plan_id = str(raw.get("id") or re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or f"plan_{idx + 1}")
    provider = str(raw.get("provider") or "other").strip().lower()
    try:
        monthly_usd = max(0.0, round(float(raw.get("monthly_usd", 0.0) or 0.0), 2))
    except (TypeError, ValueError):
        monthly_usd = 0.0
    raw_harnesses = raw.get("harnesses")
    if isinstance(raw_harnesses, list):
        harnesses = [str(h).strip().lower() for h in raw_harnesses if str(h).strip()]
    elif isinstance(raw_harnesses, str) and raw_harnesses.strip():
        harnesses = [h.strip().lower() for h in raw_harnesses.split(",") if h.strip()]
    else:
        harnesses = []
    quota_pool = _plan_effective_pool(
        {
            "id": plan_id,
            "provider": provider,
            "harnesses": harnesses,
            "quota_pool": raw.get("quota_pool"),
            "plan_pool_id": raw.get("plan_pool_id"),
        }
    )
    return {
        "id": plan_id,
        "name": name,
        "provider": provider,
        "quota_pool": quota_pool,
        "monthly_usd": monthly_usd,
        "harnesses": harnesses,
        "active": bool(raw.get("active", True)),
    }


def load_subscriptions(path: Path | str | None = None) -> list[dict[str, Any]]:
    """Load normalized user subscription plans from `subscriptions.json`."""
    resolved = resolve_subscriptions_path(path)
    if not resolved.is_file():
        return []
    try:
        raw = json.loads(resolved.read_text(encoding="utf-8"))
        items = raw.get("plans") if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            return []
        return [
            _normalize_subscription_plan(item, idx)
            for idx, item in enumerate(items)
            if isinstance(item, dict)
        ]
    except (OSError, ValueError) as exc:
        logger.debug("Failed to load subscriptions from %s: %s", resolved, exc)
        return []


def save_subscriptions(
    plans: list[dict[str, Any]],
    path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Validate, normalize, and persist user subscription plans to `subscriptions.json`."""
    resolved = resolve_subscriptions_path(path)
    normalized = [
        _normalize_subscription_plan(item, idx)
        for idx, item in enumerate(plans or [])
        if isinstance(item, dict)
    ]
    resolved.parent.mkdir(parents=True, exist_ok=True)
    tmp = resolved.with_name(f".{resolved.name}.tmp.{os.getpid()}")
    tmp.write_text(
        json.dumps({"plans": normalized, "updated_at": _utc_iso()}, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp, resolved)
    clear_universal_spend_cache()
    return normalized


def _read_proxy_ledger_rows(
    shield_db_path: Path | str | None = None,
    since_ts: float | None = None,
) -> list[dict[str, Any]]:
    """Read raw `proxy_finops_ledger` rows from the shield SQLite DB."""
    db_p = _resolve_shield_db_path(shield_db_path)
    if not db_p.is_file():
        return []
    conn: sqlite3.Connection | None = None
    try:
        conn = connect_sqlite(db_p, readonly=True, busy_timeout_ms=5000, row_factory=sqlite3.Row)
        tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='proxy_finops_ledger'"
        ).fetchone()
        if not tbl:
            return []
        sql = (
            "SELECT id, timestamp, client_slug, workflow_slug, provider, "
            "requested_model, routed_model, route_mode, uncached_input_tokens, "
            "cache_write_tokens, cache_read_tokens, output_tokens, baseline_usd, "
            "actual_usd, net_usd_saved, missed_usd_community_cap, subscription_equiv_usd "
            "FROM proxy_finops_ledger"
        )
        params: tuple[Any, ...] = ()
        if since_ts is not None:
            sql += " WHERE timestamp >= ?"
            params = (float(since_ts),)
        sql += " ORDER BY timestamp ASC, id ASC"
        return [dict(r) for r in conn.execute(sql, params).fetchall()]
    except sqlite3.Error as exc:
        logger.debug("Proxy ledger read skipped: %s", exc)
        return []
    finally:
        if conn is not None:
            conn.close()


def _read_local_metal_shield_offload(
    shield_db_path: Path | str | None = None,
    since_ts: float | None = None,
) -> dict[str, Any]:
    """Read local Ollama/MLX (`:9379`) & `inferssd` (`:8080`) offloaded tokens ($0 cash)."""
    db_p = _resolve_shield_db_path(shield_db_path)
    out: dict[str, Any] = {
        "events": 0,
        "tokens": 0,
        "api_equiv_usd": 0.0,
        "actual_billed_usd": 0.0,
        "by_day": {},
        "by_hour": {},
    }
    if not db_p.is_file():
        return out
    conn: sqlite3.Connection | None = None
    try:
        conn = connect_sqlite(db_p, readonly=True, busy_timeout_ms=5000, row_factory=sqlite3.Row)
        tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='shield_savings_ledger'"
        ).fetchone()
        if not tbl:
            return out
        sql = (
            "SELECT timestamp, event_type, action_mode, model_name, target, "
            "raw_tokens_est, compressed_tokens_est, tokens_saved "
            "FROM shield_savings_ledger"
        )
        params: tuple[Any, ...] = ()
        if since_ts is not None:
            sql += " WHERE timestamp >= ?"
            params = (float(since_ts),)
        rows = conn.execute(sql, params).fetchall()
        for r in rows:
            ev_t = str(r["event_type"] or "").strip().lower()
            act_m = str(r["action_mode"] or "").strip().lower()
            mod_n = str(r["model_name"] or "").strip().lower()
            is_local = (
                ev_t in _LOCAL_SHIELD_EVENT_TYPES
                or act_m in _LOCAL_SHIELD_EVENT_TYPES
                or any(p in mod_n for p in ("qwen", "llama", "gemma", "mlx", "ollama", "inferssd", "local"))
            )
            if not is_local:
                continue
            ts = float(r["timestamp"] or 0.0)
            tok = max(int(r["tokens_saved"] or 0), int(r["raw_tokens_est"] or 0))
            if tok <= 0:
                continue
            rate = _lookup_model_rate(mod_n or "claude-sonnet-4-5", event_ts=ts)
            if rate <= 0.0:
                rate = 3.0
            usd = (tok / 1_000_000.0) * rate
            out["events"] += 1
            out["tokens"] += tok
            out["api_equiv_usd"] += usd
            day_k = _utc_day(ts)
            hour_k = _utc_hour(ts)
            d_ent = out["by_day"].setdefault(day_k, {"tokens": 0, "api_equiv_usd": 0.0})
            d_ent["tokens"] += tok
            d_ent["api_equiv_usd"] += usd
            h_ent = out["by_hour"].setdefault(hour_k, {"tokens": 0, "api_equiv_usd": 0.0})
            h_ent["tokens"] += tok
            h_ent["api_equiv_usd"] += usd
        out["api_equiv_usd"] = round(out["api_equiv_usd"], 4)
        return out
    except sqlite3.Error as exc:
        logger.debug("Local Metal offload read skipped: %s", exc)
        return out
    finally:
        if conn is not None:
            conn.close()


def _collect_claude_desktop_logs(
    claude_desktop_dir: Path | str | None = None,
    since_ts: float | None = None,
) -> dict[str, Any]:
    """Scan Claude Desktop local logs/MCP events (never real home dir during pytest)."""
    out: dict[str, Any] = {
        "threads": 0,
        "events": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "api_equiv_usd": 0.0,
        "by_day": {},
    }
    env_dir = wbc_path_env("WBC_CLAUDE_DESKTOP_LOGS_DIR")
    if claude_desktop_dir is not None:
        target_dir: Path | None = Path(claude_desktop_dir).expanduser()
    elif env_dir is not None:
        target_dir = env_dir
    elif _is_testing_env():
        target_dir = None
    else:
        target_dir = Path.home() / "Library" / "Application Support" / "Claude" / "logs"

    if target_dir is None or not target_dir.is_dir():
        return out

    file_count = 0
    for fpath in sorted(target_dir.rglob("*")):
        if not fpath.is_file() or fpath.suffix.lower() not in (".log", ".jsonl"):
            continue
        try:
            st = fpath.stat()
        except OSError:
            continue
        if since_ts is not None and st.st_mtime < since_ts:
            continue
        if st.st_size > 16 * 1024 * 1024:
            continue
        file_count += 1
        try:
            text = fpath.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        day_k = _utc_day(st.st_mtime)
        if fpath.suffix.lower() == ".jsonl":
            for ln in text.splitlines():
                ls = ln.strip()
                if not ls:
                    continue
                try:
                    obj = json.loads(ls)
                except ValueError:
                    continue
                if not isinstance(obj, dict):
                    continue
                ev_ts = _parse_timestamp_any(obj.get("timestamp") or obj.get("created_at")) or st.st_mtime
                if since_ts is not None and ev_ts < since_ts:
                    continue
                in_t = max(0, int(obj.get("input_tokens") or 0))
                out_t = max(0, int(obj.get("output_tokens") or 0))
                if in_t == 0 and out_t == 0:
                    in_t = 1200
                    out_t = 250
                usd = (in_t / 1_000_000.0) * 3.0 + (out_t / 1_000_000.0) * 15.0
                out["events"] += 1
                out["input_tokens"] += in_t
                out["output_tokens"] += out_t
                out["api_equiv_usd"] += usd
                d_ent = out["by_day"].setdefault(_utc_day(ev_ts), {"tokens": 0, "api_equiv_usd": 0.0})
                d_ent["tokens"] += in_t + out_t
                d_ent["api_equiv_usd"] += usd
        else:
            mcp_hits = sum(
                1
                for ln in text.splitlines()
                if any(tok in ln.lower() for tok in ("mcp", "tool_call", "completion", "wbc_"))
            )
            if mcp_hits > 0:
                in_t = mcp_hits * 1200
                out_t = mcp_hits * 250
                usd = (in_t / 1_000_000.0) * 3.0 + (out_t / 1_000_000.0) * 15.0
                out["events"] += mcp_hits
                out["input_tokens"] += in_t
                out["output_tokens"] += out_t
                out["api_equiv_usd"] += usd
                d_ent = out["by_day"].setdefault(day_k, {"tokens": 0, "api_equiv_usd": 0.0})
                d_ent["tokens"] += in_t + out_t
                d_ent["api_equiv_usd"] += usd

    out["threads"] = file_count if out["events"] > 0 else 0
    out["api_equiv_usd"] = round(out["api_equiv_usd"], 4)
    return out


def _has_explicit_harness_override(**kwargs: Any) -> bool:
    """Return True if any explicit harness path or env override is active."""
    if any(v is not None for v in kwargs.values()):
        return True
    return any(bool(os.environ.get(k, "").strip()) for k in _HARNESS_ENV_OVERRIDES)


def _infer_repo_label(thread: dict[str, Any]) -> str:
    """Infer a concise repo label from a scanned thread record without leaking PII."""
    for key in ("repo", "repo_name", "workspace"):
        val = str(thread.get(key) or "").strip()
        if val:
            return Path(val).name or val
    prompt = str(thread.get("first_prompt") or "")
    m = re.search(r"/([A-Za-z0-9_.-]+)/(?:src|tests|app|packages)/", prompt)
    if m:
        return m.group(1)
    return str(thread.get("harness") or "workspace")


def compute_dual_metric_accounting(
    *,
    by_agent_api_equiv: dict[str, float],
    local_metal_api_equiv_usd: float,
    proxy_baseline_usd: float,
    proxy_actual_usd: float,
    net_provider_api_usd: float,
    subscriptions: list[dict[str, Any]],
    window_days: int,
    shield_quota_multiplier: float = 1.0,
    hermes_pool_spend: dict[str, float] | None = None,
    direct_realistic_saved_usd: float | None = None,
) -> dict[str, Any]:
    """Compute Dual-Metric accounting: API-Equiv Value ($) vs Actual Cash Billed ($) + Runway."""
    active_subs = [p for p in subscriptions if p.get("active", True)]
    sub_monthly_usd = round(sum(float(p.get("monthly_usd", 0.0) or 0.0) for p in active_subs), 2)
    scale = min(1.0, max(1.0, float(window_days)) / 30.0)
    sub_window_usd = round(sub_monthly_usd * scale, 2)

    covered_harnesses: set[str] = set()
    covered_providers: set[str] = set()
    for plan in active_subs:
        pool_id = _plan_effective_pool(plan)
        if pool_id and pool_id != "other":
            covered_providers.add(pool_id)
        for h in plan.get("harnesses") or []:
            h_norm = str(h).strip().lower()
            if not h_norm:
                continue
            # Keep external pilot harnesses isolated from Antigravity's google pool
            if (
                h_norm.replace("-", "_").replace(" ", "_") in EXTERNAL_PILOT_HARNESSES
                and pool_id == "google"
            ):
                continue
            covered_harnesses.add(h_norm)

    harness_api_total = 0.0
    uncovered_harness_cash = 0.0
    covered_agent_names: list[str] = []
    quota_pools: dict[str, dict[str, Any]] = {}
    for agent_key, equiv_usd in by_agent_api_equiv.items():
        if agent_key in ("local_metal", "body_proxy", "provider_api"):
            continue
        val = max(0.0, float(equiv_usd or 0.0))
        harness_api_total += val
        norm_agent = str(agent_key or "").strip().lower()
        if norm_agent in ("hermes", "hermes_agent") and hermes_pool_spend:
            attributed_sum = 0.0
            any_covered = False
            for pool_id, raw_p_usd in hermes_pool_spend.items():
                p_usd = max(0.0, float(raw_p_usd or 0.0))
                attributed_sum += p_usd
                p_cov = pool_id != "local_metal" and (pool_id in covered_providers)
                if p_cov:
                    any_covered = True
                elif pool_id != "local_metal":
                    uncovered_harness_cash += p_usd
                pool_entry = quota_pools.setdefault(
                    pool_id,
                    {
                        "pool_id": pool_id,
                        "harnesses": [],
                        "api_equiv_usd": 0.0,
                        "covered_by_sub": False,
                        "isolated_from_antigravity": pool_id == GOOGLE_ULTRA_EXTERNAL_PILOT_POOL_ID,
                    },
                )
                if agent_key not in pool_entry["harnesses"]:
                    pool_entry["harnesses"].append(agent_key)
                pool_entry["api_equiv_usd"] = round(pool_entry["api_equiv_usd"] + p_usd, 2)
                if p_cov:
                    pool_entry["covered_by_sub"] = True
            if any_covered:
                covered_agent_names.append(agent_key)
            rem = max(0.0, val - attributed_sum)
            if rem > 0.01:
                agent_pool = resolve_harness_quota_pool(norm_agent)
                uncovered_harness_cash += rem
                pool_entry = quota_pools.setdefault(
                    agent_pool,
                    {
                        "pool_id": agent_pool,
                        "harnesses": [],
                        "api_equiv_usd": 0.0,
                        "covered_by_sub": False,
                        "isolated_from_antigravity": agent_pool == GOOGLE_ULTRA_EXTERNAL_PILOT_POOL_ID,
                    },
                )
                if agent_key not in pool_entry["harnesses"]:
                    pool_entry["harnesses"].append(agent_key)
                pool_entry["api_equiv_usd"] = round(pool_entry["api_equiv_usd"] + rem, 2)
            continue

        agent_pool = resolve_harness_quota_pool(norm_agent)
        is_covered = (norm_agent in covered_harnesses) or (
            bool(agent_pool) and agent_pool in covered_providers
        )
        if is_covered:
            covered_agent_names.append(agent_key)
        else:
            uncovered_harness_cash += val

        pool_entry = quota_pools.setdefault(
            agent_pool,
            {
                "pool_id": agent_pool,
                "harnesses": [],
                "api_equiv_usd": 0.0,
                "covered_by_sub": False,
                "isolated_from_antigravity": agent_pool == GOOGLE_ULTRA_EXTERNAL_PILOT_POOL_ID,
            },
        )
        pool_entry["harnesses"].append(agent_key)
        pool_entry["api_equiv_usd"] = round(pool_entry["api_equiv_usd"] + val, 2)
        if is_covered:
            pool_entry["covered_by_sub"] = True

    api_equiv_usd = round(
        harness_api_total
        + max(0.0, float(local_metal_api_equiv_usd or 0.0))
        + max(0.0, float(proxy_baseline_usd or 0.0))
        + max(0.0, float(net_provider_api_usd or 0.0)),
        2,
    )
    metered_api_usd = round(
        uncovered_harness_cash
        + max(0.0, float(proxy_actual_usd or 0.0))
        + max(0.0, float(net_provider_api_usd or 0.0)),
        2,
    )
    actual_billed_usd = round(sub_window_usd + metered_api_usd, 2)

    local_metal_usd = round(max(0.0, float(local_metal_api_equiv_usd or 0.0)), 2)
    cloud_quota_used_usd = round(max(0.0, api_equiv_usd - local_metal_usd), 2)

    if actual_billed_usd > 0.0:
        sub_stretch = round(max(1.0, api_equiv_usd / actual_billed_usd), 2)
    else:
        sub_stretch = 1.0
    shield_quota_mult = round(max(1.0, float(shield_quota_multiplier or 1.0)), 2)

    if direct_realistic_saved_usd is not None:
        cloud_quota_avoided_usd = round(max(0.0, float(direct_realistic_saved_usd or 0.0)), 2)
        if cloud_quota_used_usd <= 0.0:
            quota_runway_mult = 1.0
            quota_runway_status = (
                "local_only" if (local_metal_usd > 0.0 or cloud_quota_avoided_usd > 0.0) else "idle"
            )
        else:
            quota_runway_mult = round(
                max(1.0, (cloud_quota_used_usd + cloud_quota_avoided_usd) / cloud_quota_used_usd),
                2,
            )
            quota_runway_status = "low_sample" if cloud_quota_used_usd < 2.0 else "ok"
    else:
        cloud_quota_avoided_usd = 0.0
        quota_runway_mult = shield_quota_mult
        if cloud_quota_used_usd <= 0.0:
            quota_runway_status = "local_only" if local_metal_usd > 0.0 else "idle"
        else:
            quota_runway_status = "low_sample" if cloud_quota_used_usd < 2.0 else "ok"

    quota_runway_gain_pct = round(max(0.0, (quota_runway_mult - 1.0) * 100.0), 1)

    return {
        "api_equiv_usd": api_equiv_usd,
        "actual_billed_usd": actual_billed_usd,
        "subscription_monthly_usd": sub_monthly_usd,
        "subscription_window_usd": sub_window_usd,
        "metered_api_usd": metered_api_usd,
        "local_metal_value_usd": local_metal_usd,
        "cloud_quota_used_usd": cloud_quota_used_usd,
        "cloud_quota_avoided_usd": cloud_quota_avoided_usd,
        "quota_runway_mult": quota_runway_mult,
        "quota_runway_gain_pct": quota_runway_gain_pct,
        "quota_runway_status": quota_runway_status,
        "shield_quota_mult": shield_quota_mult,
        "subscription_stretch_mult": sub_stretch,
        "covered_harnesses": sorted(set(covered_agent_names)),
        "quota_pools": quota_pools,
    }


def _read_timestamped_savings_weights(
    shield_db_path: Path,
    since_ts: float | None,
    shield_summary: dict[str, Any],
    proxy_rows: list[dict[str, Any]],
) -> dict[str, dict[str, dict[str, float]]]:
    """Aggregate raw unscaled daily/hourly savings weights from event timestamps."""
    by_day: dict[str, dict[str, float]] = {}
    by_hour: dict[str, dict[str, float]] = {}

    def _add_weight(ts_val: float, f_val: float, r_val: float, c_val: float) -> None:
        d_k = _utc_day(ts_val)
        h_k = _utc_hour(ts_val)
        d_b = by_day.setdefault(d_k, {"floor": 0.0, "real": 0.0, "ceil": 0.0})
        d_b["floor"] += max(0.0, f_val)
        d_b["real"] += max(0.0, r_val)
        d_b["ceil"] += max(0.0, c_val)
        h_b = by_hour.setdefault(h_k, {"floor": 0.0, "real": 0.0, "ceil": 0.0})
        h_b["floor"] += max(0.0, f_val)
        h_b["real"] += max(0.0, r_val)
        h_b["ceil"] += max(0.0, c_val)

    def _table_cols(conn: sqlite3.Connection, table_name: str) -> set[str]:
        tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (table_name,),
        ).fetchone()
        if not tbl:
            return set()
        return {str(row[1]) for row in conn.execute(f"PRAGMA table_info({table_name})").fetchall()}

    if shield_db_path.is_file():
        conn: sqlite3.Connection | None = None
        try:
            conn = connect_sqlite(shield_db_path, readonly=True, busy_timeout_ms=5000, row_factory=sqlite3.Row)

            sl_cols = _table_cols(conn, "shield_savings_ledger")
            if "timestamp" in sl_cols:
                sel_cols = ["timestamp"] + [
                    c
                    for c in ("tokens_saved", "model_name", "usd_saved", "raw_tokens_est")
                    if c in sl_cols
                ]
                for r in conn.execute(f"SELECT {', '.join(sel_cols)} FROM shield_savings_ledger").fetchall():
                    ts = _parse_timestamp_any(r["timestamp"])
                    if not ts or ts <= 0.0:
                        continue
                    if since_ts is not None and ts < since_ts:
                        continue
                    usd_col = float(r["usd_saved"] or 0.0) if "usd_saved" in sl_cols else 0.0
                    if usd_col > 0.0:
                        base_u = usd_col
                    else:
                        tok = max(0, int(r["tokens_saved"] or 0)) if "tokens_saved" in sl_cols else 0
                        m_name = str(r["model_name"] or "") if "model_name" in sl_cols else ""
                        rate = _lookup_model_rate(m_name or "claude-sonnet-4-5", event_ts=ts) or 3.0
                        base_u = (tok / 1_000_000.0) * rate
                    if base_u > 0.0:
                        _add_weight(ts, base_u, base_u * 1.15, base_u * 2.0)

            for wf_tbl in ("compiled_workflow_runs", "shield_workflow_runs"):
                wf_cols = _table_cols(conn, wf_tbl)
                if "timestamp" in wf_cols:
                    sel_wf = ["timestamp"] + [
                        c for c in ("passed", "est_usd_saved", "est_tokens_avoided") if c in wf_cols
                    ]
                    for r in conn.execute(f"SELECT {', '.join(sel_wf)} FROM {wf_tbl}").fetchall():
                        ts = _parse_timestamp_any(r["timestamp"])
                        if not ts or ts <= 0.0:
                            continue
                        if since_ts is not None and ts < since_ts:
                            continue
                        if "passed" in wf_cols and not bool(int(r["passed"] or 0)):
                            continue
                        wf_u = float(r["est_usd_saved"] or 0.0) if "est_usd_saved" in wf_cols else 0.0
                        if wf_u <= 0.0 and "est_tokens_avoided" in wf_cols:
                            wf_u = (max(0, int(r["est_tokens_avoided"] or 0)) / 1_000_000.0) * 3.0
                        if wf_u > 0.0:
                            _add_weight(ts, wf_u, wf_u, wf_u)

            fl_cols = _table_cols(conn, "shield_flush_lineage")
            if "timestamp" in fl_cols and "parent_flushed_ctx_tokens" in fl_cols:
                for r in conn.execute(
                    "SELECT timestamp, parent_flushed_ctx_tokens FROM shield_flush_lineage"
                ).fetchall():
                    ts = _parse_timestamp_any(r["timestamp"])
                    if not ts or ts <= 0.0:
                        continue
                    if since_ts is not None and ts < since_ts:
                        continue
                    fl_u = (max(0, int(r["parent_flushed_ctx_tokens"] or 0)) / 1_000_000.0) * 0.45
                    if fl_u > 0.0:
                        _add_weight(ts, fl_u * 0.6, fl_u, fl_u * 3.0)
        except sqlite3.Error as exc:
            logger.debug("Timestamped savings weights read skipped: %s", exc)
        finally:
            if conn is not None:
                conn.close()

    for pr in proxy_rows:
        ts = _parse_timestamp_any(pr.get("timestamp"))
        if not ts or ts <= 0.0:
            continue
        if since_ts is not None and ts < since_ts:
            continue
        p_u = max(0.0, float(pr.get("net_usd_saved", 0.0) or 0.0))
        if p_u > 0.0:
            _add_weight(ts, p_u, p_u, p_u)

    sub_stats = (shield_summary or {}).get("subagent_stats") or {}
    for d_k, dv in (sub_stats.get("by_day") or {}).items():
        r_val = max(0.0, float(dv.get("realistic_usd", 0.0) or 0.0))
        c_val = max(r_val, float(dv.get("ceiling_usd", 0.0) or 0.0))
        if r_val > 0.0 or c_val > 0.0:
            d_b = by_day.setdefault(d_k, {"floor": 0.0, "real": 0.0, "ceil": 0.0})
            d_b["real"] += r_val
            d_b["ceil"] += c_val
    for h_k, hv in (sub_stats.get("by_hour") or {}).items():
        r_val = max(0.0, float(hv.get("realistic_usd", 0.0) or 0.0))
        c_val = max(r_val, float(hv.get("ceiling_usd", 0.0) or 0.0))
        if r_val > 0.0 or c_val > 0.0:
            h_b = by_hour.setdefault(h_k, {"floor": 0.0, "real": 0.0, "ceil": 0.0})
            h_b["real"] += r_val
            h_b["ceil"] += c_val

    return {"by_day": by_day, "by_hour": by_hour}


def _build_timeseries(
    *,
    threads: list[dict[str, Any]],
    proxy_rows: list[dict[str, Any]],
    local_offload: dict[str, Any],
    desktop_data: dict[str, Any],
    net_api_buckets: list[dict[str, Any]],
    savings_range: dict[str, Any],
    covered_agents: set[str],
    sub_window_usd: float,
    window_days: int,
    savings_weights: dict[str, dict[str, dict[str, float]]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Build daily (window) and 48h hourly timeseries with cumulative spend & 3-tier savings."""
    now_ts = time.time()
    cutoff_48h = now_ts - 48 * 3600.0

    daily_map: dict[str, dict[str, Any]] = {}
    hourly_map: dict[str, dict[str, Any]] = {}

    def _ensure_bucket(container: dict[str, dict[str, Any]], key: str) -> dict[str, Any]:
        return container.setdefault(
            key,
            {
                "bucket": key,
                "api_equiv_usd": 0.0,
                "actual_billed_usd": 0.0,
                "tokens": 0,
                "wasted_tokens": 0,
                "input_tokens": 0,
                "steps_sum": 0,
                "threads": 0,
            },
        )

    def _parse_thread_timestamp(th: dict[str, Any], fallback_ts: float) -> tuple[float, bool]:
        """Resolve a thread dict's UTC epoch without shifting naive local `last_modified_str` by TZ offset."""
        raw_ts = th.get("timestamp")
        if raw_ts is not None and raw_ts != "":
            parsed = _parse_timestamp_any(raw_ts)
            if parsed is not None:
                return parsed, True
        lms = str(th.get("last_modified_str") or "").strip()
        if lms:
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
                try:
                    # `finops_audit` formats `last_modified_str` via local `datetime.fromtimestamp(mtime)`
                    return datetime.datetime.strptime(lms, fmt).timestamp(), True
                except ValueError:
                    continue
            parsed_lms = _parse_timestamp_any(lms)
            if parsed_lms is not None:
                return parsed_lms, True
        return fallback_ts, False

    for th in threads:
        ts, has_ts = _parse_thread_timestamp(th, now_ts)
        d_k = _utc_day(ts)
        h_k = _utc_hour(ts)
        agent = str(th.get("harness") or "antigravity").lower()
        eq_u = max(
            0.0,
            float(th.get("exact_api_spend_usd") or th.get("estimated_spend_usd") or 0.0),
        )
        act_u = 0.0 if agent in covered_agents else eq_u
        in_tok = max(0, int(th.get("actual_cumulative_input_tokens") or 0))
        out_tok = max(0, int(th.get("output_tokens") or 0))
        w_tok = max(0, int(th.get("wasted_bloat_tokens") or 0))
        steps = max(0, int(th.get("steps") or 0))

        for b in (_ensure_bucket(daily_map, d_k),) + (
            (_ensure_bucket(hourly_map, h_k),) if (has_ts and ts >= cutoff_48h) else ()
        ):
            b["api_equiv_usd"] += eq_u
            b["actual_billed_usd"] += act_u
            b["tokens"] += in_tok + out_tok
            b["input_tokens"] += in_tok
            b["wasted_tokens"] += w_tok
            b["steps_sum"] += steps
            b["threads"] += 1

    for pr in proxy_rows:
        ts = _parse_timestamp_any(pr.get("timestamp")) or now_ts
        d_k = _utc_day(ts)
        h_k = _utc_hour(ts)
        b_u = max(0.0, float(pr.get("baseline_usd", 0.0) or 0.0))
        a_u = max(0.0, float(pr.get("actual_usd", 0.0) or 0.0))
        toks = (
            max(0, int(pr.get("uncached_input_tokens", 0) or 0))
            + max(0, int(pr.get("cache_write_tokens", 0) or 0))
            + max(0, int(pr.get("cache_read_tokens", 0) or 0))
            + max(0, int(pr.get("output_tokens", 0) or 0))
        )
        for b in (_ensure_bucket(daily_map, d_k),) + (
            (_ensure_bucket(hourly_map, h_k),) if ts >= cutoff_48h else ()
        ):
            b["api_equiv_usd"] += b_u
            b["actual_billed_usd"] += a_u
            b["tokens"] += toks

    for d_k, loc_d in (local_offload.get("by_day") or {}).items():
        b = _ensure_bucket(daily_map, d_k)
        b["api_equiv_usd"] += float(loc_d.get("api_equiv_usd", 0.0) or 0.0)
        b["tokens"] += int(loc_d.get("tokens", 0) or 0)

    for h_k, loc_h in (local_offload.get("by_hour") or {}).items():
        ts_h = _parse_timestamp_any(f"{h_k}:00:00Z") or now_ts
        if ts_h >= cutoff_48h:
            b = _ensure_bucket(hourly_map, h_k)
            b["api_equiv_usd"] += float(loc_h.get("api_equiv_usd", 0.0) or 0.0)
            b["tokens"] += int(loc_h.get("tokens", 0) or 0)

    for d_k, desk_d in (desktop_data.get("by_day") or {}).items():
        b = _ensure_bucket(daily_map, d_k)
        eq_u = float(desk_d.get("api_equiv_usd", 0.0) or 0.0)
        b["api_equiv_usd"] += eq_u
        if "claude_desktop" not in covered_agents:
            b["actual_billed_usd"] += eq_u
        b["tokens"] += int(desk_d.get("tokens", 0) or 0)

    for nb in net_api_buckets:
        ts = _parse_timestamp_any(nb.get("timestamp")) or now_ts
        d_k = _utc_day(ts)
        h_k = _utc_hour(ts)
        net_u = float(nb.get("net_usd", 0.0) or 0.0)
        net_t = int(nb.get("net_tokens", 0) or 0)
        for b in (_ensure_bucket(daily_map, d_k),) + (
            (_ensure_bucket(hourly_map, h_k),) if ts >= cutoff_48h else ()
        ):
            b["api_equiv_usd"] += net_u
            b["actual_billed_usd"] += net_u
            b["tokens"] += net_t

    sw = savings_weights or {"by_day": {}, "by_hour": {}}
    day_weights = sw.get("by_day") or {}
    hour_weights = sw.get("by_hour") or {}

    for d_k, w_d in day_weights.items():
        if (
            float(w_d.get("floor", 0.0) or 0.0) > 0.0
            or float(w_d.get("real", 0.0) or 0.0) > 0.0
            or float(w_d.get("ceil", 0.0) or 0.0) > 0.0
        ):
            _ensure_bucket(daily_map, d_k)

    for h_k, w_h in hour_weights.items():
        if (
            float(w_h.get("floor", 0.0) or 0.0) > 0.0
            or float(w_h.get("real", 0.0) or 0.0) > 0.0
            or float(w_h.get("ceil", 0.0) or 0.0) > 0.0
        ):
            ts_h = _parse_timestamp_any(f"{h_k}:00:00Z")
            if ts_h is not None and ts_h >= cutoff_48h:
                _ensure_bucket(hourly_map, h_k)

    tot_floor = float(savings_range.get("floor_usd", 0.0) or 0.0)
    tot_real = float(savings_range.get("realistic_usd", 0.0) or 0.0)
    tot_ceil = float(savings_range.get("ceiling_usd", 0.0) or 0.0)

    full_window_w_totals = {
        "floor": sum(float(v.get("floor", 0.0) or 0.0) for v in day_weights.values()),
        "real": sum(float(v.get("real", 0.0) or 0.0) for v in day_weights.values()),
        "ceil": sum(float(v.get("ceil", 0.0) or 0.0) for v in day_weights.values()),
    }

    def _finalize(
        container: dict[str, dict[str, Any]],
        *,
        add_sub_daily: bool,
        weight_map: dict[str, dict[str, float]],
        full_window_weight_totals: dict[str, float],
    ) -> list[dict[str, Any]]:
        ordered = [container[k] for k in sorted(container.keys())]
        n_b = len(ordered)
        total_eq = sum(float(x["api_equiv_usd"]) for x in ordered)
        daily_sub = (sub_window_usd / max(1, min(window_days, max(1, n_b)))) if add_sub_daily else 0.0

        eff_weights: dict[str, dict[str, float]] = {}
        use_eq_cap = bool(add_sub_daily and total_eq > 0.0)
        capped_real_sum = 0.0
        for x in ordered:
            b_k = x["bucket"]
            bw = weight_map.get(b_k) or {}
            wf_raw = max(0.0, float(bw.get("floor", 0.0) or 0.0))
            wr_raw = max(0.0, float(bw.get("real", 0.0) or 0.0))
            wc_raw = max(0.0, float(bw.get("ceil", 0.0) or 0.0))
            if use_eq_cap:
                cap_r = max(0.0, float(x["api_equiv_usd"])) * 1.25
                wr_c = min(wr_raw, cap_r)
                wf_c = min(wf_raw, cap_r)
                wc_c = min(wc_raw, cap_r * 2.5)
                eff_weights[b_k] = {"floor": wf_c, "real": wr_c, "ceil": wc_c}
                capped_real_sum += wr_c
            else:
                eff_weights[b_k] = {"floor": wf_raw, "real": wr_raw, "ceil": wc_raw}
        if use_eq_cap and capped_real_sum <= 0.0:
            # Fallback if all positive weights were on $0-spend buckets (e.g. isolated shield-only tests)
            for x in ordered:
                b_k = x["bucket"]
                bw = weight_map.get(b_k) or {}
                eff_weights[b_k] = {
                    "floor": max(0.0, float(bw.get("floor", 0.0) or 0.0)),
                    "real": max(0.0, float(bw.get("real", 0.0) or 0.0)),
                    "ceil": max(0.0, float(bw.get("ceil", 0.0) or 0.0)),
                }

        sum_w_floor = sum(float(eff_weights[x["bucket"]]["floor"]) for x in ordered)
        sum_w_real = sum(float(eff_weights[x["bucket"]]["real"]) for x in ordered)
        sum_w_ceil = sum(float(eff_weights[x["bucket"]]["ceil"]) for x in ordered)

        full_w_floor = float(full_window_weight_totals.get("floor", 0.0) or 0.0)
        full_w_real = float(full_window_weight_totals.get("real", 0.0) or 0.0)
        full_w_ceil = float(full_window_weight_totals.get("ceil", 0.0) or 0.0)

        if add_sub_daily:
            target_floor = tot_floor
            target_real = tot_real
            target_ceil = tot_ceil
        elif full_w_real > 0.0:
            scale_r = min(1.0, sum_w_real / full_w_real)
            scale_f = min(1.0, sum_w_floor / full_w_floor) if full_w_floor > 0.0 else scale_r
            scale_c = min(1.0, sum_w_ceil / full_w_ceil) if full_w_ceil > 0.0 else scale_r
            target_floor = tot_floor * scale_f
            target_real = tot_real * scale_r
            target_ceil = tot_ceil * scale_c
        else:
            daily_total_eq = sum(float(v["api_equiv_usd"]) for v in daily_map.values())
            eq_scale = min(1.0, total_eq / daily_total_eq) if daily_total_eq > 0.0 else 1.0
            target_floor = tot_floor * eq_scale
            target_real = tot_real * eq_scale
            target_ceil = tot_ceil * eq_scale

        cum_eq = cum_act = cum_f = cum_r = cum_c = 0.0
        rows_out: list[dict[str, Any]] = []
        for idx, item in enumerate(ordered):
            eq_u = float(item["api_equiv_usd"])
            act_u = float(item["actual_billed_usd"]) + daily_sub
            if sum_w_real > 0.0:
                bw = eff_weights.get(item["bucket"]) or {}
                w_f = max(0.0, float(bw.get("floor", 0.0) or 0.0))
                w_r = max(0.0, float(bw.get("real", 0.0) or 0.0))
                w_c = max(0.0, float(bw.get("ceil", 0.0) or 0.0))
                share_r = w_r / sum_w_real
                share_f = (w_f / sum_w_floor) if sum_w_floor > 0.0 else share_r
                share_c = (w_c / sum_w_ceil) if sum_w_ceil > 0.0 else share_r
                f_u = target_floor * share_f
                r_u = target_real * share_r
                c_u = target_ceil * share_c
            else:
                share = (eq_u / total_eq) if total_eq > 0 else (1.0 / n_b if n_b > 0 else 0.0)
                f_u = target_floor * share
                r_u = target_real * share
                c_u = target_ceil * share
                if idx == n_b - 1 and total_eq <= 0.0 and n_b == 1:
                    f_u, r_u, c_u = target_floor, target_real, target_ceil

            f_u = max(0.0, f_u)
            r_u = max(f_u, r_u)
            c_u = max(r_u, c_u)

            cum_eq += eq_u
            cum_act += act_u
            cum_f += f_u
            cum_r += r_u
            cum_c += c_u
            in_tok = int(item["input_tokens"])
            w_tok = int(item["wasted_tokens"])
            th_cnt = int(item["threads"])
            rows_out.append(
                {
                    "bucket": item["bucket"],
                    "api_equiv_usd": round(eq_u, 4),
                    "actual_billed_usd": round(act_u, 4),
                    "cum_api_equiv_usd": round(cum_eq, 2),
                    "cum_actual_billed_usd": round(cum_act, 2),
                    "floor_saved_usd": round(f_u, 4),
                    "realistic_saved_usd": round(r_u, 4),
                    "ceiling_saved_usd": round(c_u, 4),
                    "cum_floor_saved_usd": round(cum_f, 2),
                    "cum_realistic_saved_usd": round(cum_r, 2),
                    "cum_ceiling_saved_usd": round(cum_c, 2),
                    "bloat_pct": round((w_tok / in_tok) * 100.0, 1) if in_tok > 0 else 0.0,
                    "bloat_tokens": w_tok,
                    "avg_steps": round(int(item["steps_sum"]) / th_cnt, 1) if th_cnt > 0 else 0.0,
                    "threads": th_cnt,
                    "tokens": int(item["tokens"]),
                }
            )
        return rows_out

    return {
        "daily": _finalize(
            daily_map,
            add_sub_daily=True,
            weight_map=day_weights,
            full_window_weight_totals=full_window_w_totals,
        ),
        "hourly_48h": _finalize(
            hourly_map,
            add_sub_daily=False,
            weight_map=hour_weights,
            full_window_weight_totals=full_window_w_totals,
        ),
    }


def _safe_immune_scorecard(window: str) -> dict[str, Any]:
    """Read immune scorecard for heal splits while respecting test isolation."""
    if (
        _is_testing_env()
        and not wbc_str_env("WBC_DATA_DIR")
        and not wbc_str_env("WBC_IMMUNE_AUDIT_LOG")
    ):
        return {}
    try:
        return get_immune_pre_post_scorecard(limit=200, window=window)
    except (OSError, ValueError, RuntimeError) as exc:
        logger.debug("Immune scorecard read skipped: %s", exc)
        return {}


def get_universal_spend_report(
    window: str = "30d",
    db_path: Path | str | None = None,
    shield_db_path: Path | str | None = None,
    subscriptions_path: Path | str | None = None,
    sync_providers: bool = False,
    *,
    brain_dir: Path | str | None = None,
    claude_dir: Path | str | None = None,
    cursor_dir: Path | str | None = None,
    codex_dir: Path | str | None = None,
    grok_dir: Path | str | None = None,
    grok_build_dir: Path | str | None = None,
    hermes_dir: Path | str | None = None,
    claude_desktop_dir: Path | str | None = None,
    config_dir: Path | str | None = None,
    transport: Callable[..., Any] | None = None,
    use_cache: bool = True,
    home_dir: Path | str | None = None,
    fleet_dir: Path | str | None = None,
    cohort_id: str | None = None,
    license_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Collect and unify AI spend, local Metal offload, proxy ledger, and 3-tier savings."""
    window_label, window_days, since_ts = _parse_window(window)
    resolved_finops_db = resolve_finops_db_path(db_path)
    resolved_shield_db = _resolve_shield_db_path(shield_db_path)
    resolved_subs_path = resolve_subscriptions_path(subscriptions_path)

    has_custom_paths = any(
        x is not None
        for x in (
            brain_dir,
            claude_dir,
            cursor_dir,
            codex_dir,
            grok_dir,
            grok_build_dir,
            hermes_dir,
            claude_desktop_dir,
            transport,
            home_dir,
            fleet_dir,
            cohort_id,
            license_fingerprint,
        )
    )
    cache_key = (
        f"today:{int(since_ts)}" if window_label == "today" and since_ts is not None else window_label,
        str(resolved_finops_db),
        str(resolved_shield_db),
        str(resolved_subs_path),
        str(config_dir or ""),
        bool(sync_providers),
    )
    coalesce = bool(use_cache and not has_custom_paths and not sync_providers)
    wait_event: threading.Event | None = None
    if coalesce:
        with _CACHE_LOCK:
            cached = _SPEND_REPORT_CACHE.get(cache_key)
            if cached is not None and (time.time() - cached[0]) < CACHE_TTL_SECONDS:
                return dict(cached[1])
            if cache_key in _SPEND_IN_FLIGHT:
                wait_event = _SPEND_EVENTS.get(cache_key)
            else:
                _SPEND_IN_FLIGHT.add(cache_key)
                _SPEND_EVENTS[cache_key] = threading.Event()

    if wait_event is not None:
        wait_event.wait(timeout=_SPEND_WAIT_TIMEOUT_SEC)
        with _CACHE_LOCK:
            cached_after = _SPEND_REPORT_CACHE.get(cache_key)
            if cached_after is not None:
                return dict(cached_after[1])
            last_good = _LAST_GOOD_SPEND_CACHE.get(cache_key)
            if last_good is not None:
                return dict(last_good)

    acquired_leader = bool(coalesce and wait_event is None)
    try:
        return _collect_universal_spend_report(
            window_label=window_label,
            window_days=window_days,
            since_ts=since_ts,
            resolved_finops_db=resolved_finops_db,
            resolved_shield_db=resolved_shield_db,
            resolved_subs_path=resolved_subs_path,
            sync_providers=sync_providers,
            brain_dir=brain_dir,
            claude_dir=claude_dir,
            cursor_dir=cursor_dir,
            codex_dir=codex_dir,
            grok_dir=grok_dir,
            grok_build_dir=grok_build_dir,
            hermes_dir=hermes_dir,
            claude_desktop_dir=claude_desktop_dir,
            config_dir=config_dir,
            transport=transport,
            use_cache=use_cache,
            has_custom_paths=has_custom_paths,
            cache_key=cache_key,
            home_dir=home_dir,
            fleet_dir=fleet_dir,
            cohort_id=cohort_id,
            license_fingerprint=license_fingerprint,
        )
    except Exception:
        if use_cache and not has_custom_paths:
            with _CACHE_LOCK:
                last_good = _LAST_GOOD_SPEND_CACHE.get(cache_key)
                if last_good is not None:
                    return dict(last_good)
        raise
    finally:
        if acquired_leader:
            with _CACHE_LOCK:
                _SPEND_IN_FLIGHT.discard(cache_key)
                ev = _SPEND_EVENTS.pop(cache_key, None)
                if ev is not None:
                    ev.set()


def _collect_universal_spend_report(
    *,
    window_label: str,
    window_days: int,
    since_ts: float | None,
    resolved_finops_db: Path,
    resolved_shield_db: Path,
    resolved_subs_path: Path,
    sync_providers: bool,
    brain_dir: Path | str | None,
    claude_dir: Path | str | None,
    cursor_dir: Path | str | None,
    codex_dir: Path | str | None,
    grok_dir: Path | str | None,
    claude_desktop_dir: Path | str | None,
    config_dir: Path | str | None,
    transport: Callable[..., Any] | None,
    use_cache: bool,
    has_custom_paths: bool,
    cache_key: tuple[Any, ...],
    grok_build_dir: Path | str | None = None,
    hermes_dir: Path | str | None = None,
    home_dir: Path | str | None = None,
    fleet_dir: Path | str | None = None,
    cohort_id: str | None = None,
    license_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Execute the uncached Universal Spend scan and populate caches."""

    # 1. Coding Harnesses (finops_audit)
    harness_audit: dict[str, Any] = {}
    if not _is_testing_env() or _has_explicit_harness_override(
        brain_dir=brain_dir,
        claude_dir=claude_dir,
        cursor_dir=cursor_dir,
        codex_dir=codex_dir,
        grok_dir=grok_dir,
        grok_build_dir=grok_build_dir,
        hermes_dir=hermes_dir,
    ):
        try:
            harness_audit = audit_historical_spend(
                days=window_days,
                top=10_000,
                brain_dir=Path(brain_dir) if brain_dir is not None else None,
                claude_dir=Path(claude_dir) if claude_dir is not None else None,
                cursor_dir=Path(cursor_dir) if cursor_dir is not None else None,
                codex_dir=Path(codex_dir) if codex_dir is not None else None,
                grok_dir=Path(grok_dir) if grok_dir is not None else None,
                grok_build_dir=Path(grok_build_dir) if grok_build_dir is not None else None,
                hermes_dir=Path(hermes_dir) if hermes_dir is not None else None,
                since_ts=since_ts if window_label == "today" else None,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            logger.debug("audit_historical_spend skipped: %s", exc)
            harness_audit = {}

    threads: list[dict[str, Any]] = list(harness_audit.get("top_bloated_conversations") or [])
    harness_breakdown = harness_audit.get("harness_breakdown") or {}

    # 2. Claude Desktop / MCP + Local Metal Offload ($0 cash, positive API-Equiv)
    desktop_data = _collect_claude_desktop_logs(
        claude_desktop_dir=claude_desktop_dir,
        since_ts=since_ts,
    )
    local_offload = _read_local_metal_shield_offload(
        shield_db_path=resolved_shield_db,
        since_ts=since_ts,
    )

    # 3. `body proxy` (`proxy_finops_ledger`)
    proxy_rows = _read_proxy_ledger_rows(
        shield_db_path=resolved_shield_db,
        since_ts=since_ts,
    )
    proxy_summary = {
        "calls": len(proxy_rows),
        "baseline_usd": round(sum(float(r.get("baseline_usd", 0.0) or 0.0) for r in proxy_rows), 4),
        "actual_usd": round(sum(float(r.get("actual_usd", 0.0) or 0.0) for r in proxy_rows), 4),
        "net_usd_saved": round(sum(float(r.get("net_usd_saved", 0.0) or 0.0) for r in proxy_rows), 4),
        "missed_usd_community_cap": round(
            sum(float(r.get("missed_usd_community_cap", 0.0) or 0.0) for r in proxy_rows), 4
        ),
        "subscription_equiv_usd": round(
            sum(float(r.get("subscription_equiv_usd", 0.0) or 0.0) for r in proxy_rows), 4
        ),
        "tokens": sum(
            int(r.get("uncached_input_tokens", 0) or 0)
            + int(r.get("cache_write_tokens", 0) or 0)
            + int(r.get("cache_read_tokens", 0) or 0)
            + int(r.get("output_tokens", 0) or 0)
            for r in proxy_rows
        ),
    }

    # 4. Optional Provider Usage API Connectors + Proxy Dedup
    sync_result: dict[str, Any] | None = None
    if sync_providers:
        sync_result = sync_provider_usage(
            window_days=window_days,
            transport=transport,
            config_dir=config_dir,
            shield_db_path=resolved_shield_db,
        )
    prov_cache = _load_provider_cache(config_dir=config_dir)
    raw_api_buckets = [
        b
        for b in (prov_cache.get("buckets") or [])
        if since_ts is None or (_parse_timestamp_any(b.get("timestamp")) or 0.0) >= since_ts
    ]
    dedup = deduplicate_proxy_vs_usage_api(raw_api_buckets, proxy_rows)
    net_api_buckets = dedup["net_buckets"]
    connectors_status = get_provider_connectors_status(config_dir=config_dir)

    # 5. Subscriptions & Dual-Metric Accounting
    subscriptions = load_subscriptions(resolved_subs_path)
    active_subs = [s for s in subscriptions if s.get("active", True)]
    covered_agents: set[str] = set()
    covered_provs: set[str] = set()
    for sub in active_subs:
        pool_id = _plan_effective_pool(sub)
        if pool_id and pool_id != "other":
            covered_provs.add(pool_id)
        for h in sub.get("harnesses") or []:
            h_norm = str(h).lower()
            if (
                h_norm.replace("-", "_").replace(" ", "_") in EXTERNAL_PILOT_HARNESSES
                and pool_id == "google"
            ):
                continue
            covered_agents.add(h_norm)

    by_agent: dict[str, dict[str, Any]] = {}
    by_model_agg: dict[str, dict[str, Any]] = {}
    by_repo_agg: dict[str, dict[str, Any]] = {}

    def _add_model(model_name: str, turns: int, tokens: int, api_usd: float) -> None:
        m_key = str(model_name or "unknown").strip() or "unknown"
        fam = normalize_model_family(m_key)
        entry = by_model_agg.setdefault(
            m_key,
            {"model": m_key, "family": fam, "turns": 0, "tokens": 0, "api_equiv_usd": 0.0},
        )
        entry["turns"] += max(0, turns)
        entry["tokens"] += max(0, tokens)
        entry["api_equiv_usd"] += max(0.0, api_usd)

    def _add_repo(repo_name: str, tokens: int, wasted: int, api_usd: float) -> None:
        r_key = str(repo_name or "workspace").strip() or "workspace"
        entry = by_repo_agg.setdefault(
            r_key,
            {
                "repo": r_key,
                "threads": 0,
                "tokens": 0,
                "wasted_tokens": 0,
                "api_equiv_usd": 0.0,
            },
        )
        entry["threads"] += 1
        entry["tokens"] += max(0, tokens)
        entry["wasted_tokens"] += max(0, wasted)
        entry["api_equiv_usd"] += max(0.0, api_usd)

    total_core_tokens = 0
    total_bloat_tokens = 0
    total_marathon_bloat_tokens = 0
    total_shell_bloat_tokens = 0
    total_read_bloat_tokens = 0
    total_local_offload_tokens = int(local_offload["tokens"])
    model_usage_by_id: dict[str, dict[str, Any]] = dict(
        harness_audit.get("model_usage_by_id") or {}
    )
    hermes_pool_spend: dict[str, float] = {}

    for th in threads:
        h_key = str(th.get("harness") or "antigravity").lower()
        h_label = str((harness_breakdown.get(h_key) or {}).get("label") or h_key)
        eq_u = max(
            0.0,
            float(th.get("exact_api_spend_usd") or th.get("estimated_spend_usd") or 0.0),
        )
        in_tok = max(0, int(th.get("actual_cumulative_input_tokens") or 0))
        out_tok = max(0, int(th.get("output_tokens") or 0))
        w_tok = max(0, int(th.get("wasted_bloat_tokens") or 0))
        q_tok = max(0, int(th.get("quadratic_post_saturation_tokens") or 0))
        sh_tok = max(0, int(th.get("shell_dump_bloat_tokens") or 0))
        rd_tok = max(0, int(th.get("monster_read_bloat_tokens") or 0))
        if (sh_tok + rd_tok) == 0 and w_tok > q_tok:
            sh_tok = max(0, int(th.get("unfiltered_tool_bloat_tokens") or (w_tok - q_tok)))
        steps = max(0, int(th.get("steps") or 0))
        turns = max(0, int(th.get("planner_turns") or 0))
        total_bloat_tokens += w_tok
        total_marathon_bloat_tokens += min(w_tok, q_tok)
        rem_tool_tok = max(0, w_tok - min(w_tok, q_tok))
        if (sh_tok + rd_tok) > rem_tool_tok and (sh_tok + rd_tok) > 0:
            s_ratio = float(rem_tool_tok) / float(sh_tok + rd_tok)
            rd_alloc = round(rd_tok * s_ratio)
            sh_alloc = max(0, rem_tool_tok - rd_alloc)
        else:
            rd_alloc = rd_tok
            sh_alloc = sh_tok
        total_shell_bloat_tokens += sh_alloc
        total_read_bloat_tokens += rd_alloc
        total_core_tokens += max(0, (in_tok + out_tok) - w_tok)

        ag = by_agent.setdefault(
            h_key,
            {
                "agent": h_key,
                "label": h_label,
                "threads": 0,
                "steps": 0,
                "turns": 0,
                "tokens": 0,
                "wasted_tokens": 0,
                "api_equiv_usd": 0.0,
                "actual_billed_usd": 0.0,
            },
        )
        ag["threads"] += 1
        ag["steps"] += steps
        ag["turns"] += turns
        ag["tokens"] += in_tok + out_tok
        ag["wasted_tokens"] += w_tok
        ag["api_equiv_usd"] += eq_u

        if h_key in ("hermes", "hermes_agent"):
            session_mu = (
                th.get("_model_usage")
                or th.get("model_usage")
                or model_usage_by_id.get(str(th.get("conv_id") or ""))
            )
            if isinstance(session_mu, dict) and session_mu:
                for mu in session_mu.values():
                    m_label = str(mu.get("label") or mu.get("key") or "unknown")
                    pool = resolve_model_provider_pool(
                        m_label,
                        billing_provider=mu.get("billing_provider"),
                        is_local=bool(mu.get("is_local")),
                    )
                    m_usd = 0.0 if pool == "local_metal" else max(0.0, float(mu.get("spend_usd") or 0.0))
                    hermes_pool_spend[pool] = hermes_pool_spend.get(pool, 0.0) + m_usd
                    m_tok = (
                        int(mu.get("billed_input_tokens") or 0)
                        + int(mu.get("cache_create_tokens") or 0)
                        + int(mu.get("cache_read_tokens") or 0)
                        + int(mu.get("output_tokens") or 0)
                    )
                    _add_model(m_label, int(mu.get("turns") or 1), m_tok, m_usd)
            else:
                pool = resolve_model_provider_pool(str(th.get("primary_model") or ""))
                hermes_pool_spend[pool] = hermes_pool_spend.get(pool, 0.0) + eq_u
                _add_model(str(th.get("primary_model") or "unknown"), turns or 1, in_tok + out_tok, eq_u)
        else:
            _add_model(str(th.get("primary_model") or "unknown"), turns or 1, in_tok + out_tok, eq_u)
        _add_repo(_infer_repo_label(th), in_tok + out_tok, w_tok, eq_u)

    if desktop_data["events"] > 0:
        d_tok = int(desktop_data["input_tokens"]) + int(desktop_data["output_tokens"])
        total_core_tokens += d_tok
        by_agent["claude_desktop"] = {
            "agent": "claude_desktop",
            "label": "Claude Desktop / MCP",
            "threads": int(desktop_data["threads"]),
            "steps": int(desktop_data["events"]),
            "turns": int(desktop_data["events"]),
            "tokens": d_tok,
            "wasted_tokens": 0,
            "api_equiv_usd": float(desktop_data["api_equiv_usd"]),
            "actual_billed_usd": 0.0,
        }
        _add_model("claude-desktop", int(desktop_data["events"]), d_tok, float(desktop_data["api_equiv_usd"]))

    if local_offload["events"] > 0 or local_offload["tokens"] > 0:
        by_agent["local_metal"] = {
            "agent": "local_metal",
            "label": "Local Metal (MLX / Ollama / :8080)",
            "threads": 0,
            "steps": int(local_offload["events"]),
            "turns": int(local_offload["events"]),
            "tokens": int(local_offload["tokens"]),
            "wasted_tokens": 0,
            "api_equiv_usd": float(local_offload["api_equiv_usd"]),
            "actual_billed_usd": 0.0,
        }
        _add_model("local-metal", int(local_offload["events"]), int(local_offload["tokens"]), float(local_offload["api_equiv_usd"]))

    if proxy_summary["calls"] > 0:
        total_core_tokens += int(proxy_summary["tokens"])
        by_agent["body_proxy"] = {
            "agent": "body_proxy",
            "label": "body proxy Gateway",
            "threads": 0,
            "steps": int(proxy_summary["calls"]),
            "turns": int(proxy_summary["calls"]),
            "tokens": int(proxy_summary["tokens"]),
            "wasted_tokens": 0,
            "api_equiv_usd": float(proxy_summary["baseline_usd"]),
            "actual_billed_usd": float(proxy_summary["actual_usd"]),
        }
        for pr in proxy_rows:
            pr_tok = (
                int(pr.get("uncached_input_tokens", 0) or 0)
                + int(pr.get("cache_write_tokens", 0) or 0)
                + int(pr.get("cache_read_tokens", 0) or 0)
                + int(pr.get("output_tokens", 0) or 0)
            )
            _add_model(
                str(pr.get("routed_model") or pr.get("requested_model") or "proxy"),
                1,
                pr_tok,
                float(pr.get("baseline_usd", 0.0) or 0.0),
            )

    if net_api_buckets:
        net_tok_tot = sum(int(b.get("net_tokens", 0) or 0) for b in net_api_buckets)
        total_core_tokens += net_tok_tot
        by_agent["provider_api"] = {
            "agent": "provider_api",
            "label": "Direct Provider APIs (Deduped)",
            "threads": 0,
            "steps": len(net_api_buckets),
            "turns": len(net_api_buckets),
            "tokens": net_tok_tot,
            "wasted_tokens": 0,
            "api_equiv_usd": float(dedup["net_api_usd"]),
            "actual_billed_usd": float(dedup["net_api_usd"]),
        }
        for nb in net_api_buckets:
            _add_model(
                str(nb.get("model") or nb.get("provider") or "api"),
                1,
                int(nb.get("net_tokens", 0) or 0),
                float(nb.get("net_usd", 0.0) or 0.0),
            )

    # Shield 3-Tier Savings Range + Immune Heal Split
    shield_summary: dict[str, Any] = {}
    if resolved_shield_db.is_file() or not _is_testing_env():
        try:
            shield_summary = get_shield_savings_summary(
                db_path=resolved_shield_db if has_custom_paths else None,
                window=window_label,
                skip_side_effects=True,
            )
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
            logger.debug("Shield summary skipped: %s", exc)
            shield_summary = {}

    raw_sr = dict(shield_summary.get("savings_range") or {})
    immune_sc = _safe_immune_scorecard(window_label)
    savings_range = {
        "floor_usd": round(float(raw_sr.get("floor_usd", 0.0) or 0.0), 2),
        "direct_realistic_usd": round(
            float(
                raw_sr.get("direct_realistic_usd")
                if raw_sr.get("direct_realistic_usd") is not None
                else raw_sr.get("floor_usd", 0.0)
            )
            or 0.0,
            2,
        ),
        "realistic_usd": round(float(raw_sr.get("realistic_usd", 0.0) or 0.0), 2),
        "direct_ceiling_usd": round(
            float(
                raw_sr.get("direct_ceiling_usd")
                if raw_sr.get("direct_ceiling_usd") is not None
                else raw_sr.get("ceiling_usd", 0.0)
            )
            or 0.0,
            2,
        ),
        "ceiling_usd": round(float(raw_sr.get("ceiling_usd", 0.0) or 0.0), 2),
        "floor_tokens": int(raw_sr.get("floor_tokens", 0) or 0),
        "realistic_tokens": int(raw_sr.get("realistic_tokens", 0) or 0),
        "ceiling_tokens": int(raw_sr.get("ceiling_tokens", 0) or 0),
        "empirical_cache_mult": float(raw_sr.get("empirical_cache_mult", 0.10) or 0.10),
        "components": dict(raw_sr.get("components") or {}),
        "token_heals_count": int(immune_sc.get("token_heals_count", 0) or 0),
        "hygiene_heals_count": int(immune_sc.get("hygiene_heals_count", 0) or 0),
        "per_heal_tokens_saved": float(immune_sc.get("per_heal_tokens_saved", 0.0) or 0.0),
        "per_heal_usd_saved": float(immune_sc.get("per_heal_usd_saved", 0.0) or 0.0),
        "unified_dollars_saved_est": float(shield_summary.get("unified_dollars_saved_est", 0.0) or 0.0),
    }

    by_agent_api_equiv = {k: float(v["api_equiv_usd"]) for k, v in by_agent.items()}
    dual_metric = compute_dual_metric_accounting(
        by_agent_api_equiv=by_agent_api_equiv,
        local_metal_api_equiv_usd=float(local_offload["api_equiv_usd"]),
        proxy_baseline_usd=float(proxy_summary["baseline_usd"]),
        proxy_actual_usd=float(proxy_summary["actual_usd"]),
        net_provider_api_usd=float(dedup["net_api_usd"]),
        subscriptions=subscriptions,
        window_days=window_days,
        shield_quota_multiplier=float(shield_summary.get("quota_multiplier_est", 1.0) or 1.0),
        hermes_pool_spend=hermes_pool_spend or None,
        direct_realistic_saved_usd=float(savings_range.get("direct_realistic_usd", 0.0) or 0.0),
    )

    covered_set = set(dual_metric["covered_harnesses"]) | covered_agents
    from whole_body_compute.finops.subscription_detect import (
        compute_subscription_attribution,
    )

    sub_attr = compute_subscription_attribution(
        by_agent_api_equiv=by_agent_api_equiv,
        covered_harnesses=covered_set,
        covered_providers=covered_provs,
        metered_api_usd=float(dual_metric.get("metered_api_usd", 0.0) or 0.0),
        resolve_pool_fn=resolve_harness_quota_pool,
        threads=threads,
        model_usage_by_id=model_usage_by_id,
        home_dir=home_dir,
        claude_creds_path=(Path(claude_dir) / ".credentials.json") if claude_dir is not None else None,
        codex_auth_path=(Path(codex_dir) / "auth.json") if codex_dir is not None else None,
        grok_auth_path=(Path(grok_dir) / "auth.json") if grok_dir is not None else None,
    )
    dual_metric.update(sub_attr)
    for k, ag in by_agent.items():
        if k == "local_metal":
            ag["actual_billed_usd"] = 0.0
            ag["covered_by_sub"] = False
            ag["quota_pool"] = "local_metal"
        elif k in ("body_proxy", "provider_api"):
            ag["covered_by_sub"] = False
            ag["quota_pool"] = k
        else:
            if k in ("hermes", "hermes_agent") and hermes_pool_spend:
                non_local = [(p, u) for p, u in hermes_pool_spend.items() if p != "local_metal" and u > 0.0]
                pool_id = max(non_local, key=lambda item: item[1])[0] if non_local else "local_metal"
            else:
                pool_id = resolve_harness_quota_pool(k)
            is_cov = (k in covered_set) or (bool(pool_id) and pool_id in covered_provs)
            ag["covered_by_sub"] = is_cov
            ag["actual_billed_usd"] = 0.0 if is_cov else round(float(ag["api_equiv_usd"]), 2)
            ag["quota_pool"] = pool_id
        ag["api_equiv_usd"] = round(float(ag["api_equiv_usd"]), 2)
        ag["actual_billed_usd"] = round(float(ag["actual_billed_usd"]), 2)
        ag["bloat_pct"] = (
            round((int(ag["wasted_tokens"]) / max(1, int(ag["tokens"]))) * 100.0, 1)
            if int(ag["tokens"]) > 0
            else 0.0
        )

    total_model_usd = sum(float(m["api_equiv_usd"]) for m in by_model_agg.values())
    by_model: list[dict[str, Any]] = []
    flagship_usd = 0.0
    cheap_usd = 0.0
    for m in sorted(by_model_agg.values(), key=lambda x: (x["api_equiv_usd"], x["tokens"]), reverse=True):
        m_usd = float(m["api_equiv_usd"])
        m_low = str(m["model"] or "").strip().lower()
        if any(
            k in m_low
            for k in (
                "haiku",
                "luna",
                "mini",
                "nano",
                "flash",
                "fast",
                "hydrogen",
                "helium",
                "local-metal",
                "local_metal",
                "qwen",
                "ollama",
                "mlx",
            )
        ):
            cheap_usd += m_usd
        elif any(
            k in m_low
            for k in (
                "opus",
                "gpt-6.2-sol",
                "gpt-6-sol",
                "gpt-6.2-astra",
                "codex-auto-review",
                "gpt-5-pro",
                "o1-pro",
                "o3-pro",
                "grok-4",
                "grok-3",
                "carbon",
                "argon",
            )
        ):
            flagship_usd += m_usd
        by_model.append(
            {
                "model": m["model"],
                "family": m["family"],
                "turns": int(m["turns"]),
                "tokens": int(m["tokens"]),
                "api_equiv_usd": round(m_usd, 2),
                "share_pct": round((m_usd / total_model_usd) * 100.0, 1) if total_model_usd > 0 else 0.0,
            }
        )

    xhigh_sessions = 0
    high_or_xhigh_sessions = 0
    headless_runs = 0
    headless_tokens = 0
    headless_usd = 0.0
    headless_zero_yield = 0
    headless_by_runner: dict[str, dict[str, Any]] = {}
    for th in threads:
        pm_low = str(th.get("primary_model") or "").strip().lower()
        eff_low = str(th.get("reasoning_effort") or "").strip().lower()
        if "(xhigh)" in pm_low or eff_low == "xhigh":
            xhigh_sessions += 1
            high_or_xhigh_sessions += 1
        elif "(high)" in pm_low or eff_low == "high":
            high_or_xhigh_sessions += 1
        if th.get("headless_cli") or th.get("ephemeral_exec"):
            h_in = max(0, int(th.get("actual_cumulative_input_tokens") or 0))
            h_out = max(0, int(th.get("output_tokens") or 0))
            h_tok = h_in + h_out
            h_usd = max(
                0.0,
                float(th.get("exact_api_spend_usd") or th.get("estimated_spend_usd") or 0.0),
            )
            runner_key = str(
                th.get("top_tool")
                or ("codex_exec_ephemeral" if th.get("ephemeral_exec") else th.get("harness") or "headless")
            ).strip()
            headless_runs += 1
            headless_tokens += h_tok
            headless_usd += h_usd
            if th.get("zero_yield_run"):
                headless_zero_yield += 1
            re_ent = headless_by_runner.setdefault(
                runner_key,
                {
                    "runner": runner_key,
                    "harness": str(th.get("harness") or "unknown").lower(),
                    "runs": 0,
                    "tokens": 0,
                    "api_equiv_usd": 0.0,
                    "zero_yield_runs": 0,
                },
            )
            re_ent["runs"] += 1
            re_ent["tokens"] += h_tok
            re_ent["api_equiv_usd"] = round(float(re_ent["api_equiv_usd"]) + h_usd, 4)
            if th.get("zero_yield_run"):
                re_ent["zero_yield_runs"] += 1
    failed_retry_sessions = int(harness_audit.get("failed_retry_sessions", 0) or 0)
    headless_fleet = {
        "runs": headless_runs,
        "tokens": headless_tokens,
        "api_equiv_usd": round(headless_usd, 2),
        "zero_yield_runs": headless_zero_yield,
        "failed_retry_sessions": failed_retry_sessions,
        "by_runner": sorted(
            headless_by_runner.values(),
            key=lambda x: (float(x["api_equiv_usd"]), int(x["runs"])),
            reverse=True,
        ),
    }
    model_mix_summary = {
        "top_model": str(by_model[0]["model"]) if by_model else "none",
        "flagship_model_share_pct": round((flagship_usd / total_model_usd) * 100.0, 1) if total_model_usd > 0 else 0.0,
        "cheap_model_share_pct": round((cheap_usd / total_model_usd) * 100.0, 1) if total_model_usd > 0 else 0.0,
        "xhigh_reasoning_sessions": xhigh_sessions,
        "high_reasoning_share_pct": round((high_or_xhigh_sessions / len(threads)) * 100.0, 1) if threads else 0.0,
        "failed_retry_sessions": failed_retry_sessions,
    }
    from whole_body_compute.finops.headless_alerts import evaluate_headless_fleet_alerts

    headless_alerts = evaluate_headless_fleet_alerts(
        headless_fleet=headless_fleet,
        model_mix_summary=model_mix_summary,
        by_model=by_model,
        threads=threads,
        failed_retry_sessions=failed_retry_sessions,
    )

    by_repo: list[dict[str, Any]] = []
    for r in sorted(by_repo_agg.values(), key=lambda x: (x["api_equiv_usd"], x["tokens"]), reverse=True):
        r_tok = int(r["tokens"])
        r_w = int(r["wasted_tokens"])
        by_repo.append(
            {
                "repo": r["repo"],
                "threads": int(r["threads"]),
                "tokens": r_tok,
                "wasted_tokens": r_w,
                "bloat_pct": round((r_w / r_tok) * 100.0, 1) if r_tok > 0 else 0.0,
                "api_equiv_usd": round(float(r["api_equiv_usd"]), 2),
            }
        )

    tot_cb = total_core_tokens + total_bloat_tokens + total_local_offload_tokens
    core_vs_bloat = {
        "core_tokens": total_core_tokens,
        "bloat_tokens": total_bloat_tokens,
        "local_offload_tokens": total_local_offload_tokens,
        "total_tokens": tot_cb,
        "bloat_pct": round((total_bloat_tokens / tot_cb) * 100.0, 1) if tot_cb > 0 else 0.0,
        "core_pct": round((total_core_tokens / tot_cb) * 100.0, 1) if tot_cb > 0 else 0.0,
        "model_version": "calibrated_v19",
        "bloat_breakdown": {
            "marathon_tail_tokens": total_marathon_bloat_tokens,
            "shell_dump_tokens": total_shell_bloat_tokens,
            "monster_read_tokens": total_read_bloat_tokens,
        },
    }

    savings_weights = _read_timestamped_savings_weights(
        resolved_shield_db,
        since_ts=since_ts,
        shield_summary=shield_summary,
        proxy_rows=proxy_rows,
    )

    timeseries = _build_timeseries(
        threads=threads,
        proxy_rows=proxy_rows,
        local_offload=local_offload,
        desktop_data=desktop_data,
        net_api_buckets=net_api_buckets,
        savings_range=savings_range,
        covered_agents=covered_set,
        sub_window_usd=float(dual_metric["subscription_window_usd"]),
        window_days=window_days,
        savings_weights=savings_weights,
    )

    from whole_body_compute.finops.fleet_rollup import sync_fleet_rollup

    by_pool_usd = {
        str(pool_id): round(float(p_info.get("api_equiv_usd", 0.0) or 0.0), 2)
        for pool_id, p_info in (dual_metric.get("quota_pools") or {}).items()
    }
    by_agent_usd = {
        str(ag_key): round(float(ag_info.get("api_equiv_usd", 0.0) or 0.0), 2)
        for ag_key, ag_info in (by_agent or {}).items()
    }
    sr_comps = savings_range.get("components") or {}
    sr_subagent = float(sr_comps.get("subagent_snowball_realistic_usd", 0.0) or 0.0)
    sr_floor = float(savings_range.get("floor_usd", 0.0) or 0.0)
    sr_realistic = float(savings_range.get("realistic_usd", 0.0) or 0.0)
    sr_direct_realistic = float(
        savings_range.get("direct_realistic_usd")
        if savings_range.get("direct_realistic_usd") is not None
        else max(sr_floor, sr_realistic - sr_subagent)
    )
    sr_direct_ceiling = float(
        savings_range.get("direct_ceiling_usd")
        if savings_range.get("direct_ceiling_usd") is not None
        else savings_range.get("ceiling_usd", sr_direct_realistic) or 0.0
    )
    fleet_info = sync_fleet_rollup(
        window=window_label,
        api_equiv_usd=float(dual_metric.get("api_equiv_usd", 0.0) or 0.0),
        actual_billed_usd=float(dual_metric.get("actual_billed_usd", 0.0) or 0.0),
        tokens=int(core_vs_bloat.get("total_tokens", 0) or 0),
        by_pool_usd=by_pool_usd,
        by_agent_usd=by_agent_usd,
        savings_direct_realistic_usd=sr_direct_realistic,
        savings_floor_usd=sr_floor,
        savings_direct_ceiling_usd=sr_direct_ceiling,
        savings_realistic_usd=sr_realistic,
        savings_subagent_offload_usd=sr_subagent,
        fleet_dir=fleet_dir,
        cohort_id=cohort_id,
        license_fingerprint=license_fingerprint,
        config_dir=config_dir,
    )

    from whole_body_compute.finops.spend_categories import (
        build_spend_categories_and_rollups,
    )

    category_rollups = build_spend_categories_and_rollups(
        threads=threads,
        proxy_rows=proxy_rows,
        net_api_buckets=net_api_buckets,
        local_offload=local_offload,
        desktop_data=desktop_data,
        subscriptions=subscriptions,
        by_agent=by_agent,
        failed_retry_sessions=failed_retry_sessions,
        window_days=window_days,
        direct_saved_usd=sr_direct_realistic,
    )

    report: dict[str, Any] = {
        "window": window_label,
        "window_days": window_days,
        "generated_at": _utc_iso(),
        "finops_db_path": str(resolved_finops_db),
        "shield_db_path": str(resolved_shield_db),
        "dual_metric": dual_metric,
        "fleet_siblings": fleet_info["fleet_siblings"],
        "fleet_current_account_label": fleet_info.get("fleet_current_account_label", ""),
        "machine_fleet_total_usd": fleet_info["machine_fleet_total_usd"],
        "machine_fleet_savings_direct_usd": fleet_info.get("machine_fleet_savings_direct_usd", 0.0),
        "machine_fleet_savings_floor_usd": fleet_info.get("machine_fleet_savings_floor_usd", 0.0),
        "machine_fleet_savings_ceiling_usd": fleet_info.get("machine_fleet_savings_ceiling_usd", 0.0),
        "machine_fleet_savings_total_usd": fleet_info.get("machine_fleet_savings_total_usd", 0.0),
        "machine_fleet_savings_subagent_offload_usd": fleet_info.get("machine_fleet_savings_subagent_offload_usd", 0.0),
        "fleet_by_agent_usd": fleet_info["fleet_by_agent_usd"],
        "savings_range": savings_range,
        "by_agent": by_agent,
        "by_model": by_model,
        "model_mix_summary": model_mix_summary,
        "failed_retry_sessions": failed_retry_sessions,
        "headless_fleet": headless_fleet,
        "headless_alerts": headless_alerts,
        "by_repo": by_repo,
        "by_category": category_rollups["by_category"],
        "cuttable_gauges": category_rollups["cuttable_gauges"],
        "pace_vs_budget": category_rollups["pace_vs_budget"],
        "subscription_roi": category_rollups["subscription_roi"],
        "delivery_efficiency": category_rollups["delivery_efficiency"],
        "projects_pnl": category_rollups["projects_pnl"],
        "actionable_fixes": category_rollups["actionable_fixes"],
        "categories_taxonomy": category_rollups["taxonomy"],
        "core_vs_bloat": core_vs_bloat,
        "timeseries": timeseries,
        "subscriptions": subscriptions,
        "providers": {
            "connectors": connectors_status,
            "dedup": {k: v for k, v in dedup.items() if k != "net_buckets"},
            "sync_result": sync_result,
        },
        "proxy_summary": proxy_summary,
        "proxy_rows": proxy_rows,
        "local_offload": {
            "events": int(local_offload["events"]),
            "tokens": int(local_offload["tokens"]),
            "api_equiv_usd": float(local_offload["api_equiv_usd"]),
            "actual_billed_usd": 0.0,
        },
        "threads": threads,
    }

    if use_cache and not has_custom_paths:
        with _CACHE_LOCK:
            now_done = time.time()
            _SPEND_REPORT_CACHE[cache_key] = (now_done, dict(report))
            _LAST_GOOD_SPEND_CACHE[cache_key] = dict(report)
            if sync_providers:
                non_sync_key = (*cache_key[:-1], False)
                _SPEND_REPORT_CACHE[non_sync_key] = (now_done, dict(report))
                _LAST_GOOD_SPEND_CACHE[non_sync_key] = dict(report)
    return report


def format_universal_spend_receipt(report: dict[str, Any]) -> str:
    """Render a compact ASCII terminal receipt for `body spend`."""
    dm = report.get("dual_metric") or {}
    sr = report.get("savings_range") or {}
    cb = report.get("core_vs_bloat") or {}
    by_agent = report.get("by_agent") or {}
    subs = report.get("subscriptions") or []

    win = str(report.get("window") or "30d").upper()
    eq_usd = float(dm.get("api_equiv_usd", 0.0) or 0.0)
    act_usd = float(dm.get("actual_billed_usd", 0.0) or 0.0)
    runway = float(dm.get("quota_runway_mult", 1.0) or 1.0)
    local_val = float(dm.get("local_metal_value_usd", 0.0) or 0.0)

    r_usd = float(sr.get("realistic_usd", 0.0) or 0.0)
    f_usd = float(sr.get("floor_usd", 0.0) or 0.0)
    c_usd = float(sr.get("ceiling_usd", 0.0) or 0.0)
    tok_heals = int(sr.get("token_heals_count", 0) or 0)
    hyg_heals = int(sr.get("hygiene_heals_count", 0) or 0)

    lines = [
        f"┌─ Whole Body Compute · Universal Spend ({win}) ─────────────────────",
        f"│ API-Equiv Compute Value:  ${eq_usd:,.2f}   | Actual Cash Billed: ${act_usd:,.2f}",
        f"│ Subscription Runway:      {runway:.2f}x     | Local Metal Value:  ${local_val:,.2f} ($0 cash)",
        f"│ 3-Tier Savings Range:     ${r_usd:,.2f} Realistic (${f_usd:,.2f} floor - ${c_usd:,.2f} ceiling)",
        f"│ Auto-Heal Split:          {tok_heals} Token Heals  | {hyg_heals} Hygiene Heals (0 tok)",
        f"│ Core vs. Bloat:           {float(cb.get('core_pct', 0.0)):.1f}% Core | {float(cb.get('bloat_pct', 0.0)):.1f}% Bloat ({int(cb.get('total_tokens', 0)):,} tok)",
    ]
    if by_agent:
        lines.append("├─ By Agent / Surface ───────────────────────────────────────────────")
        for _, ag in sorted(
            by_agent.items(),
            key=lambda kv: float(kv[1].get("api_equiv_usd", 0.0)),
            reverse=True,
        )[:8]:
            lbl = str(ag.get("label") or ag.get("agent") or "unknown")[:28]
            lines.append(
                f"│  {lbl:<28}  Equiv ${float(ag.get('api_equiv_usd', 0.0)):>7.2f}"
                f"  Cash ${float(ag.get('actual_billed_usd', 0.0)):>7.2f}"
                f"  ({int(ag.get('tokens', 0)):,} tok)"
            )
    hf = report.get("headless_fleet") or {}
    if int(hf.get("runs", 0) or 0) > 0:
        lines.append(
            f"│ Headless Fleet:           {int(hf.get('runs', 0))} runs | "
            f"${float(hf.get('api_equiv_usd', 0.0)):,.2f} API-equiv | "
            f"{int(hf.get('tokens', 0)):,} tok"
            + (
                f" | {int(hf.get('failed_retry_sessions', 0))} failed retries"
                if int(hf.get("failed_retry_sessions", 0) or 0) > 0
                else ""
            )
        )
    ha = report.get("headless_alerts") or {}
    ha_alerts = ha.get("alerts") if isinstance(ha, dict) else None
    if isinstance(ha_alerts, list) and ha_alerts:
        lines.append(f"├─ FinOps Guardrail Alerts ({len(ha_alerts)}) ──────────────────────────────────────")
        for al in ha_alerts[:3]:
            sev = str(al.get("severity") or "warn").upper()
            lines.append(f"│  [{sev}] {str(al.get('title') or '')[:64]}")
    if subs:
        active_subs = [s for s in subs if s.get("active", True)]
        lines.append(
            f"│ Active Subscriptions:     {len(active_subs)} plans (${float(dm.get('subscription_monthly_usd', 0.0)):.2f}/mo)"
        )
    deliv_eff = report.get("delivery_efficiency") or {}
    shipped_commits = int(deliv_eff.get("shipped_commits") or 0)
    if shipped_commits > 0:
        cpc = deliv_eff.get("cost_per_commit_usd")
        c100 = deliv_eff.get("commits_per_100_usd")
        cpc_str = f"${float(cpc):,.2f}" if cpc is not None else "--"
        c100_str = f"{float(c100):.1f}" if c100 is not None else "--"
        c_word = "commit" if shipped_commits == 1 else "commits"
        lines.append(
            f"│ Delivery Efficiency:      {shipped_commits} {c_word} ({cpc_str}/commit · {c100_str}/$100)"
        )
    likely_sub_usd = float(dm.get("subscription_likely_covered_usd", 0.0) or 0.0)
    if likely_sub_usd > 0.0:
        lines.append(
            f"│ Note: ${likely_sub_usd:,.2f} API-equiv ran via OAuth/Cursor session auth; "
            "run body spend subscriptions to mark flat-rate plans"
        )
    fleet_siblings = report.get("fleet_siblings") or []
    if fleet_siblings:
        lines.append(
            f"│ Machine Fleet ({len(fleet_siblings) + 1} users): "
            f"${float(report.get('machine_fleet_total_usd', 0.0) or 0.0):,.2f} API-equiv"
        )
    lines.append("└────────────────────────────────────────────────────────────────────")
    return "\n".join(lines)


__all__ = [
    "EXTERNAL_PILOT_HARNESSES",
    "GOOGLE_ULTRA_EXTERNAL_PILOT_POOL_ID",
    "SUPPORTED_PROVIDERS",
    "clear_universal_spend_cache",
    "compute_dual_metric_accounting",
    "deduplicate_proxy_vs_usage_api",
    "format_universal_spend_receipt",
    "get_provider_connectors_status",
    "get_universal_spend_report",
    "load_subscriptions",
    "normalize_model_family",
    "remove_provider_usage_key",
    "resolve_finops_db_path",
    "resolve_harness_quota_pool",
    "resolve_subscriptions_path",
    "resolve_wbc_finops_dir",
    "save_subscriptions",
    "set_provider_usage_key",
    "sync_provider_usage",
]
