"""Passive, read-only Hermes Agent Observer for Whole Body Compute (Phase 2).

Zero-blocking observability over Hermes Agent's SQLite state databases
(`~/.hermes/state.db` and `~/.hermes/profiles/*/state.db`):

- Strictly read-only SQLite URI connections (`?mode=ro`) with short busy timeout
  so Hermes is never blocked or locked.
- Zero prompt/message content ingestion (privacy-safe: only structural metadata
  from `sessions`, `session_model_usage`, `messages.tool_name`, non-secret
  `model:` / `fallback_providers:` config headers, and zero-PII shield events).
- Computes per-profile and fleet-wide local-vs-cloud ratios, local-first cloud
  fallback rates (all-time and rolling window), per-session context snowball
  ratios (`cache_read_per_api_call` / `cache_read_per_turn`), and Hermes Shield
  attribution (`local_scout` calls, interventions, tokens/quota saved).
- Persists atomic snapshots to `~/.whole_body_compute/run/hermes_snapshot.json`
  and incremental delta events to `~/.whole_body_compute/run/hermes_events.jsonl`
  with `0o600` permissions.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import fcntl
import hashlib
import json
import os
import re
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

from whole_body_compute.harness_digest import (
    HarnessDigest,
    classify_file_hog,
    max_size_bucket,
    sanitize_tool_names,
)

_IMPORT_HOME = Path.home()
DEFAULT_HERMES_HOME = _IMPORT_HOME / ".hermes"
DEFAULT_WBC_RUN_DIR = _IMPORT_HOME / ".whole_body_compute" / "run"

_LOCAL_MODEL_PREFIXES = (
    "qwen",
    "gemma",
    "llama",
    "mistral",
    "deepseek",
    "phi",
    "codellama",
    "starcoder",
    "mlx/",
    "ollama/",
    "voicefi-",
    "local/",
    "tev1",
)

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "0.0.0.0"})

_SAFE_EVENT_SOURCES = frozenset(
    {
        "cli",
        "slack",
        "discord",
        "telegram",
        "whatsapp",
        "imessage",
        "signal",
        "matrix",
        "irc",
        "email",
        "web",
        "api",
        "cron",
        "mcp",
        "subagent",
        "delegate",
        "hermes",
        "tui",
        "desktop",
    }
)

# Conservative blended cloud rate ($3.00 / 1M input/cache tokens) for
# `estimated_cloud_quota_saved_usd` attribution.
_BLENDED_CLOUD_USD_PER_1M_TOKENS = 3.0


def _resolve_wbc_run_dir(wbc_run_dir: Path | None = None) -> Path:
    """Resolve the WBC run directory dynamically from arg, env vars, or DEFAULT_WBC_RUN_DIR."""
    if wbc_run_dir is not None:
        return Path(wbc_run_dir).expanduser()
    env_run = os.environ.get("WBC_RUN_DIR", "").strip()
    if env_run:
        return Path(env_run).expanduser()
    env_data = os.environ.get("WBC_DATA_DIR", "").strip()
    if env_data:
        return Path(env_data).expanduser() / "run"
    if DEFAULT_WBC_RUN_DIR != _IMPORT_HOME / ".whole_body_compute" / "run":
        return Path(DEFAULT_WBC_RUN_DIR).expanduser()
    return Path.home() / ".whole_body_compute" / "run"


def _sanitize_base_url(raw_url: Any) -> str | None:
    """Strip userinfo, path, query, and fragment; keep only scheme://host[:port] or None."""
    if not isinstance(raw_url, str):
        return None
    url = raw_url.strip()
    if not url:
        return None
    try:
        parsed = urlparse(url)
        scheme = (parsed.scheme or "").lower()
        host = parsed.hostname
        if not scheme or not host:
            return None
        host_part = f"[{host}]" if ":" in host else host
        try:
            port = parsed.port
        except ValueError:
            port = None
        if port is not None:
            return f"{scheme}://{host_part}:{port}"
        return f"{scheme}://{host_part}"
    except ValueError:
        return None


def _hash_session_id(sid: str) -> str:
    """Return a short 12-char SHA-256 hex digest of a session ID for zero-PII event logs."""
    return hashlib.sha256(sid.encode("utf-8", errors="ignore")).hexdigest()[:12]


def _scrub_source(source: Any) -> str | None:
    """Scrub channel/user/handle PII from session `source` before writing JSONL events."""
    if source is None:
        return None
    raw = str(source).strip().lower()
    if not raw:
        return None
    if raw in _SAFE_EVENT_SOURCES:
        return raw
    for safe in _SAFE_EVENT_SOURCES:
        if raw.startswith((f"{safe}:", f"{safe}/", f"{safe}-", f"{safe}_")):
            return safe
    if "subagent" in raw:
        return "subagent"
    if "delegate" in raw:
        return "delegate"
    return "other"


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _parse_timestamp(val: Any) -> float | None:
    """Parse epoch float/int or ISO-8601 timestamp string into UTC epoch seconds."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            return float(s)
        except ValueError:
            pass
        try:
            if s.endswith("Z"):
                s = s[:-1] + "+00:00"
            dt = _dt.datetime.fromisoformat(s)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=_dt.timezone.utc)
            return dt.timestamp()
        except ValueError:
            return None
    return None

_SAFE_EVENT_SOURCES = frozenset(
    {
        "cli",
        "slack",
        "discord",
        "telegram",
        "whatsapp",
        "imessage",
        "signal",
        "matrix",
        "irc",
        "email",
        "web",
        "api",
        "cron",
        "mcp",
        "subagent",
        "delegate",
        "hermes",
        "tui",
        "desktop",
    }
)


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _parse_timestamp(val: Any) -> float | None:
    """Parse epoch seconds or ISO-8601 timestamp strings into float epoch seconds."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            return float(s)
        except ValueError:
            pass
        try:
            if s.endswith("Z"):
                s = s[:-1] + "+00:00"
            dt = _dt.datetime.fromisoformat(s)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=_dt.timezone.utc)
            return dt.timestamp()
        except ValueError:
            return None
    return None


def _sanitize_base_url(raw_url: Any) -> str | None:
    """Strip userinfo, path, query, and fragment; keep only scheme://host[:port]."""
    if not isinstance(raw_url, str):
        return None
    url = raw_url.strip()
    if not url:
        return None
    try:
        parsed = urlparse(url)
    except ValueError:
        return None
    scheme = (parsed.scheme or "").lower()
    host = parsed.hostname
    if not scheme or not host:
        return None
    host_part = f"[{host}]" if ":" in host else host
    try:
        port = parsed.port
    except ValueError:
        port = None
    if port is not None:
        return f"{scheme}://{host_part}:{port}"
    return f"{scheme}://{host_part}"


def _hash_session_id(session_id: str) -> str:
    return hashlib.sha256(session_id.encode("utf-8", errors="ignore")).hexdigest()[:12]


def _scrub_source(source: Any) -> str | None:
    if source is None:
        return None
    raw = str(source).strip().lower()
    if not raw:
        return None
    if raw in _SAFE_EVENT_SOURCES:
        return raw
    for prefix in _SAFE_EVENT_SOURCES:
        if raw.startswith((f"{prefix}:", f"{prefix}/", f"{prefix}-", f"{prefix}_")):
            return prefix
    if "subagent" in raw:
        return "subagent"
    if "delegate" in raw:
        return "delegate"
    return "other"


def _resolve_wbc_run_dir(wbc_run_dir: Path | None = None) -> Path:
    if wbc_run_dir is not None:
        return Path(wbc_run_dir).expanduser()
    env_run = os.environ.get("WBC_RUN_DIR", "").strip()
    if env_run:
        return Path(env_run).expanduser()
    env_data = os.environ.get("WBC_DATA_DIR", "").strip()
    if env_data:
        return Path(env_data).expanduser() / "run"
    if DEFAULT_WBC_RUN_DIR != _IMPORT_HOME / ".whole_body_compute" / "run":
        return Path(DEFAULT_WBC_RUN_DIR).expanduser()
    return Path.home() / ".whole_body_compute" / "run"


def _ensure_run_dir_0700(run_dir: Path) -> None:
    if run_dir.is_symlink():
        raise OSError(f"Refusing to use symlinked run directory: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(run_dir, 0o700)
    except OSError:
        pass


def _strip_hog_pii(hog: dict[str, Any]) -> dict[str, Any]:
    return {
        "file_class": hog.get("file_class"),
        "size_bucket": hog.get("size_bucket"),
        "reads": _safe_int(hog.get("reads")),
        "size_bytes": _safe_int(hog.get("size_bytes")),
        "estimated_lines": _safe_int(hog.get("estimated_lines")),
    }


def _sanitize_snapshot_for_persistence(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Return a zero-PII copy of `snapshot` safe for persisting to hermes_snapshot.json."""
    out = dict(snapshot)
    fleet = dict(out.get("fleet") or {})
    fleet["top_context_hogs"] = [
        _strip_hog_pii(h) for h in (fleet.get("top_context_hogs") or []) if isinstance(h, dict)
    ]
    out["fleet"] = fleet

    clean_profiles: list[dict[str, Any]] = []
    for p in out.get("profiles") or []:
        if not isinstance(p, dict):
            continue
        cp = dict(p)
        cp.pop("state_db", None)
        mem_files = cp.pop("memory_files", None)
        if isinstance(mem_files, list):
            cp["memory_files_count"] = len(mem_files)
        else:
            cp["memory_files_count"] = _safe_int(cp.get("memory_files_count"))
        cp["top_context_hogs"] = [
            _strip_hog_pii(h) for h in (cp.get("top_context_hogs") or []) if isinstance(h, dict)
        ]
        clean_profiles.append(cp)
    out["profiles"] = clean_profiles
    return out


def _estimate_cloud_quota_saved_usd(tokens_saved: int) -> float:
    """Conservative cloud quota savings estimate at $3.00 / 1M blended tokens."""
    if tokens_saved <= 0:
        return 0.0
    return round(tokens_saved * _BLENDED_CLOUD_USD_PER_1M_TOKENS / 1_000_000.0, 4)


def _compute_hermes_savings_range(
    shield_tokens_saved: int,
    local_tokens: int,
    local_scout_calls: int,
    avg_cache_read_per_call: float = 0.0,
) -> dict[str, Any]:
    """Compute a monotonic 3-tier savings range (`floor_usd <= realistic_usd <= ceiling_usd`).

    - ``floor_usd``: Direct ``wbc-shield`` trims ($3/1M) + local-first offload ($3/1M).
    - ``realistic_usd``: ``floor_usd`` + ``local_scout`` avoided full-file reads
      (6,000 tok direct + 0.10x cached re-ingest across 4 turns at $3/1M) + empirical
      cached re-ingestion on ``shield_tokens_saved`` (0.10x across 4 turns at $3/1M).
    - ``ceiling_usd``: Peak uncached API counterfactual ($5/1M) + 8-turn 0.10x
      re-ingestion on ``shield_tokens_saved``.
    """
    _ = avg_cache_read_per_call  # reserved for future empirical re-ingest calibration
    s_tok = max(0, int(shield_tokens_saved))
    l_tok = max(0, int(local_tokens))
    scouts = max(0, int(local_scout_calls))

    blended_per_tok = _BLENDED_CLOUD_USD_PER_1M_TOKENS / 1_000_000.0
    peak_per_tok = 5.0 / 1_000_000.0

    direct_shield = s_tok * blended_per_tok
    local_offload = l_tok * blended_per_tok
    local_scout_avoided_tok = scouts * 6_000
    local_scout = local_scout_avoided_tok * (1.0 + 0.10 * 4.0) * blended_per_tok
    reingest_realistic = s_tok * 0.10 * 4.0 * blended_per_tok

    floor_raw = direct_shield + local_offload
    realistic_raw = floor_raw + local_scout + reingest_realistic
    ceiling_raw = (s_tok + l_tok + scouts * 10_000) * peak_per_tok + (
        s_tok * 8.0 * 0.10 * peak_per_tok
    )

    floor_usd = round(max(0.0, floor_raw), 4)
    realistic_usd = round(max(floor_usd, realistic_raw), 4)
    ceiling_usd = round(max(realistic_usd, ceiling_raw), 4)

    return {
        "floor_usd": floor_usd,
        "realistic_usd": realistic_usd,
        "ceiling_usd": ceiling_usd,
        "breakdown": {
            "direct_shield_usd": round(max(0.0, direct_shield), 4),
            "local_offload_usd": round(max(0.0, local_offload), 4),
            "local_scout_usd": round(max(0.0, local_scout), 4),
            "reingest_realistic_usd": round(max(0.0, reingest_realistic), 4),
        },
    }


def _read_shield_events(
    run_dir: Path,
    window_hours: float = 24.0,
    now_ts: float | None = None,
) -> tuple[dict[str, dict[str, int]], dict[str, int]]:
    """Read zero-PII shield attribution events from `hermes_shield_events.jsonl`.

    Returns both all-time totals (`shield_interventions`, `shield_tokens_saved`) and
    rolling-window totals (`window_shield_interventions`, `window_shield_tokens_saved`)
    filtered by `window_hours` relative to `now_ts`. Events lacking a parseable timestamp
    are included in all-time totals and excluded from window totals unless `window_hours <= 0`.
    """
    path = run_dir / "hermes_shield_events.jsonl"
    by_profile: dict[str, dict[str, int]] = {}
    fleet_totals = {
        "shield_interventions": 0,
        "shield_tokens_saved": 0,
        "window_shield_interventions": 0,
        "window_shield_tokens_saved": 0,
    }
    if path.is_symlink() or not path.is_file():
        return by_profile, fleet_totals

    try:
        raw_lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return by_profile, fleet_totals

    effective_now = time.time() if now_ts is None else float(now_ts)
    cutoff = effective_now - (window_hours * 3600.0) if window_hours > 0 else None

    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            rec = json.loads(stripped)
        except ValueError:
            continue
        if not isinstance(rec, dict):
            continue
        try:
            tok_saved = max(0, int(rec.get("tokens_saved") or 0))
        except (TypeError, ValueError):
            tok_saved = 0

        ev_ts: float | None = None
        for ts_key in ("ts", "timestamp", "observed_at"):
            if ts_key in rec:
                ev_ts = _parse_timestamp(rec.get(ts_key))
                if ev_ts is not None:
                    break

        in_window = cutoff is None or (ev_ts is not None and ev_ts >= cutoff)

        fleet_totals["shield_interventions"] += 1
        fleet_totals["shield_tokens_saved"] += tok_saved
        if in_window:
            fleet_totals["window_shield_interventions"] += 1
            fleet_totals["window_shield_tokens_saved"] += tok_saved

        prof = str(rec.get("profile") or "").strip()
        if prof:
            bucket = by_profile.setdefault(
                prof,
                {
                    "shield_interventions": 0,
                    "shield_tokens_saved": 0,
                    "window_shield_interventions": 0,
                    "window_shield_tokens_saved": 0,
                },
            )
            bucket["shield_interventions"] += 1
            bucket["shield_tokens_saved"] += tok_saved
            if in_window:
                bucket["window_shield_interventions"] += 1
                bucket["window_shield_tokens_saved"] += tok_saved

    return by_profile, fleet_totals


def _read_day0_baseline(run_dir: Path) -> dict[str, Any] | None:
    """Read frozen Day-0 baseline from `hermes_day0_baseline.json` if valid and non-symlink."""
    path = run_dir / "hermes_day0_baseline.json"
    if path.is_symlink() or not path.is_file():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(loaded, dict):
        return None
    if "cache_read_per_api_call" not in loaded:
        return None
    return loaded


def _build_day0_baseline(fleet: dict[str, Any], now_ts: float) -> dict[str, Any]:
    return {
        "frozen_at_iso": _dt.datetime.fromtimestamp(now_ts, tz=_dt.timezone.utc).isoformat(),
        "cache_read_per_api_call": round(_safe_float(fleet.get("cache_read_per_api_call")), 1),
        "window_cache_read_per_api_call": round(
            _safe_float(fleet.get("window_cache_read_per_api_call")), 1
        ),
        "local_call_pct": round(_safe_float(fleet.get("local_call_pct")), 1),
        "cloud_cost_usd": round(max(0.0, _safe_float(fleet.get("cloud_cost_usd"))), 4),
        "api_calls_total": max(0, _safe_int(fleet.get("api_calls_total"))),
    }


def _compute_snowball_lift(
    fleet: dict[str, Any],
    day0_baseline: dict[str, Any] | None,
) -> dict[str, Any]:
    window_api_calls = max(
        0,
        _safe_int(fleet.get("window_local_api_calls"))
        + _safe_int(fleet.get("window_cloud_api_calls")),
    )
    current_win_cr = round(_safe_float(fleet.get("window_cache_read_per_api_call")), 1)
    if isinstance(day0_baseline, dict):
        baseline_cr = round(_safe_float(day0_baseline.get("cache_read_per_api_call")), 1)
    else:
        baseline_cr = round(_safe_float(fleet.get("cache_read_per_api_call")), 1)

    if baseline_cr > 0.0:
        delta_pct = round(((current_win_cr - baseline_cr) / baseline_cr) * 100.0, 1)
    else:
        delta_pct = 0.0

    confidence = "verified" if window_api_calls >= 100 else "early_signal"
    return {
        "baseline_cache_read_per_call": baseline_cr,
        "current_window_cache_read_per_call": current_win_cr,
        "cache_read_delta_pct": delta_pct,
        "window_api_calls": window_api_calls,
        "confidence": confidence,
    }


def is_local_route(
    provider: str | None,
    base_url: str | None,
    model: str | None,
) -> bool:
    """Return True if a Hermes model call ran on local/loopback inference."""
    url = (base_url or "").strip()
    if url:
        try:
            host = (urlparse(url).hostname or "").lower()
            if host in _LOOPBACK_HOSTS:
                return True
            if host:
                return False
        except ValueError:
            host = ""

    prov = (provider or "").strip().lower()
    if prov in ("ollama", "lmstudio", "llamacpp", "vllm", "mlx", "local"):
        return True

    mod = (model or "").strip().lower()
    return bool(prov in ("", "custom", "none") and mod.startswith(_LOCAL_MODEL_PREFIXES))


def discover_hermes_profiles(hermes_home: Path | None = None) -> list[dict[str, Any]]:
    """Discover root `default` and named `~/.hermes/profiles/*` databases."""
    if hermes_home is not None:
        root = Path(hermes_home).expanduser()
    elif DEFAULT_HERMES_HOME != _IMPORT_HOME / ".hermes":
        root = Path(DEFAULT_HERMES_HOME).expanduser()
    else:
        root = Path.home() / ".hermes"
    if root.is_symlink():
        return []
    profiles: list[dict[str, Any]] = []

    root_db = root / "state.db"
    if not root_db.is_symlink() and root_db.is_file():
        profiles.append(
            {
                "name": "default",
                "state_db": root_db,
                "config_yaml": root / "config.yaml",
                "memories_dir": root / "memories",
            }
        )

    profiles_dir = root / "profiles"
    if not profiles_dir.is_symlink() and profiles_dir.is_dir():
        for entry in sorted(profiles_dir.iterdir()):
            if entry.is_symlink() or not entry.is_dir():
                continue
            db = entry / "state.db"
            if not db.is_symlink() and db.is_file():
                profiles.append(
                    {
                        "name": entry.name,
                        "state_db": db,
                        "config_yaml": entry / "config.yaml",
                        "memories_dir": entry / "memories",
                    }
                )
    return profiles


def parse_profile_routing_config(config_path: Path) -> dict[str, Any]:
    """Read non-secret primary model/provider and fallback routing from config.yaml."""
    result: dict[str, Any] = {
        "primary_provider": None,
        "primary_model": None,
        "primary_base_url": None,
        "primary_is_local": False,
        "fallback_providers": [],
    }
    if config_path.is_symlink() or not config_path.is_file():
        return result

    try:
        raw_text = config_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return result

    # Prefer PyYAML safe_load when available (handles both block and flow-style YAML)
    parsed_yaml: Any = None
    try:
        import yaml  # type: ignore[import-untyped]

        parsed_yaml = yaml.safe_load(raw_text)
    except Exception:  # noqa: BLE001
        parsed_yaml = None

    if isinstance(parsed_yaml, dict):
        model_cfg = parsed_yaml.get("model")
        if isinstance(model_cfg, dict):
            prov = model_cfg.get("provider")
            mod = model_cfg.get("default")
            result["primary_provider"] = str(prov).strip() if prov is not None else None
            result["primary_model"] = str(mod).strip() if mod is not None else None
            result["primary_base_url"] = _sanitize_base_url(model_cfg.get("base_url"))
        fb_list = parsed_yaml.get("fallback_providers")
        if isinstance(fb_list, list):
            for item in fb_list:
                if not isinstance(item, dict):
                    continue
                fb_entry: dict[str, str] = {}
                for k in ("provider", "model"):
                    if item.get(k) is not None:
                        fb_entry[k] = str(item[k]).strip()
                clean_burl = _sanitize_base_url(item.get("base_url"))
                if clean_burl is not None:
                    fb_entry["base_url"] = clean_burl
                if fb_entry:
                    result["fallback_providers"].append(fb_entry)
        result["primary_is_local"] = is_local_route(
            result["primary_provider"],
            result["primary_base_url"],
            result["primary_model"],
        )
        return result

    lines = raw_text.splitlines()
    section: str | None = None
    current_fb: dict[str, str] | None = None

    for raw in lines:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue

        # Top-level YAML key (no leading spaces)
        if not raw[0].isspace():
            if current_fb:
                result["fallback_providers"].append(current_fb)
                current_fb = None
            key = stripped.split(":", 1)[0].strip()
            if key == "model":
                section = "model"
            elif key == "fallback_providers":
                section = "fallback_providers"
            else:
                section = None
            continue

        # Strip inline comments outside quotes
        clean = re.sub(r"\s+#.*$", "", stripped).strip()

        if section == "model":
            if clean.startswith("provider:"):
                result["primary_provider"] = clean.split(":", 1)[1].strip().strip("\"'")
            elif clean.startswith("default:"):
                result["primary_model"] = clean.split(":", 1)[1].strip().strip("\"'")
            elif clean.startswith("base_url:"):
                result["primary_base_url"] = _sanitize_base_url(
                    clean.split(":", 1)[1].strip().strip("\"'")
                )
        elif section == "fallback_providers":
            if clean.startswith("- "):
                if current_fb:
                    result["fallback_providers"].append(current_fb)
                current_fb = {}
                clean = clean[2:].strip()
            if current_fb is not None and ":" in clean:
                k, v = clean.split(":", 1)
                k = k.strip()
                if k in ("provider", "model"):
                    current_fb[k] = v.strip().strip("\"'")
                elif k == "base_url":
                    clean_burl = _sanitize_base_url(v.strip().strip("\"'"))
                    if clean_burl is not None:
                        current_fb[k] = clean_burl

    if current_fb:
        result["fallback_providers"].append(current_fb)

    result["primary_is_local"] = is_local_route(
        result["primary_provider"],
        result["primary_base_url"],
        result["primary_model"],
    )
    return result


def _open_readonly_sqlite(db_path: Path) -> sqlite3.Connection:
    """Open SQLite strictly read-only via URI so Hermes is never blocked."""
    encoded = quote(str(db_path.resolve()), safe="/:")
    uri = f"file:{encoded}?mode=ro"
    con = sqlite3.connect(uri, uri=True, timeout=0.5)
    con.row_factory = sqlite3.Row
    return con


def _table_columns(con: sqlite3.Connection, table: str) -> set[str]:
    try:
        rows = con.execute(f'PRAGMA table_info("{table}")').fetchall()
        return {str(r[1]) for r in rows}
    except sqlite3.Error:
        return set()


_FILE_READ_TOOL_NAMES = frozenset(
    {
        "read_file",
        "view_file",
        "read",
        "cat",
        "open_file",
        "get_file",
        "read_document",
        "read_notebook",
        "view",
    }
)
_PATH_ARG_KEYS = ("path", "file_path", "filepath", "target_file", "filename", "AbsolutePath")


def _is_file_read_tool(tool_name: str | None) -> bool:
    low = str(tool_name or "").strip().lower()
    if not low:
        return False
    return low in _FILE_READ_TOOL_NAMES or low.endswith(("_read_file", "_view_file", ".read_file"))


def _extract_path_from_args(raw_args: Any) -> str | None:
    obj = raw_args
    if isinstance(obj, str):
        stripped = obj.strip()
        if not stripped or not stripped.startswith("{"):
            return None
        try:
            obj = json.loads(stripped)
        except ValueError:
            return None
    if not isinstance(obj, dict):
        return None
    for k in _PATH_ARG_KEYS:
        val = obj.get(k)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _extract_context_hogs(
    con: sqlite3.Connection,
    mcols: set[str],
) -> dict[str, Any]:
    """Read-only extraction of local-only `top_context_hogs` and anonymous monster-doc buckets."""
    path_stats: dict[str, dict[str, int]] = {}
    call_id_to_path: dict[str, str] = {}

    def _record_read(path_str: str, size_bytes: int = 0, lines: int = 0) -> None:
        entry = path_stats.setdefault(path_str, {"reads": 0, "size_bytes": 0, "lines": 0})
        entry["reads"] += 1
        entry["size_bytes"] = max(entry["size_bytes"], size_bytes)
        entry["lines"] = max(entry["lines"], lines)

    select_cols = [
        c
        for c in ("role", "tool_name", "tool_calls", "tool_call_id", "arguments", "tool_args", "content")
        if c in mcols
    ]
    if not select_cols:
        return {
            "top_context_hogs": [],
            "monster_doc_reads": 0,
            "max_single_file_rereads": 0,
            "monster_doc_buckets": {"by_size": {}, "by_class": {}},
        }

    order_col = "id DESC" if "id" in mcols else "rowid DESC"
    try:
        rows = con.execute(
            f"SELECT {', '.join(select_cols)} FROM messages ORDER BY {order_col} LIMIT 5000"
        ).fetchall()
    except sqlite3.Error:
        rows = []

    # Process in chronological order so assistant tool_calls precede tool result content
    for r in reversed(rows):
        row_d = {c: r[c] for c in select_cols}
        # 1. Inspect structured tool_calls JSON (OpenAI / Hermes format)
        raw_tc = row_d.get("tool_calls")
        if raw_tc:
            parsed_tc: Any = raw_tc
            if isinstance(raw_tc, str):
                try:
                    parsed_tc = json.loads(raw_tc)
                except ValueError:
                    parsed_tc = None
            if isinstance(parsed_tc, dict):
                parsed_tc = [parsed_tc]
            if isinstance(parsed_tc, list):
                for call in parsed_tc:
                    if not isinstance(call, dict):
                        continue
                    fn_obj = call.get("function") if isinstance(call.get("function"), dict) else call
                    tname = fn_obj.get("name") or call.get("name")
                    if not _is_file_read_tool(tname):
                        continue
                    fpath = _extract_path_from_args(fn_obj.get("arguments") or call.get("arguments"))
                    if fpath:
                        _record_read(fpath)
                        cid = str(call.get("id") or "").strip()
                        if cid:
                            call_id_to_path[cid] = fpath

        # 2. Inspect standalone arguments/tool_args column with tool_name
        tname_col = row_d.get("tool_name")
        if _is_file_read_tool(tname_col):
            raw_arg_col = row_d.get("arguments") or row_d.get("tool_args")
            fpath = _extract_path_from_args(raw_arg_col)
            content_val = row_d.get("content")
            c_bytes = (
                len(content_val.encode("utf-8", errors="ignore"))
                if isinstance(content_val, str)
                else 0
            )
            c_lines = content_val.count("\n") + 1 if isinstance(content_val, str) and content_val else 0
            if fpath:
                _record_read(fpath, size_bytes=c_bytes, lines=c_lines)
            elif isinstance(content_val, str) and content_val.strip().startswith("{"):
                fpath2 = _extract_path_from_args(content_val)
                if fpath2:
                    _record_read(fpath2, size_bytes=c_bytes, lines=c_lines)

        # 3. Match tool result byte lengths back to previously seen tool_call_id
        cid_col = str(row_d.get("tool_call_id") or "").strip()
        if cid_col and cid_col in call_id_to_path:
            content_val = row_d.get("content")
            if isinstance(content_val, str) and content_val:
                c_bytes = len(content_val.encode("utf-8", errors="ignore"))
                c_lines = content_val.count("\n") + 1
                entry = path_stats.get(call_id_to_path[cid_col])
                if entry is not None:
                    entry["size_bytes"] = max(entry["size_bytes"], c_bytes)
                    entry["lines"] = max(entry["lines"], c_lines)

    all_hogs: list[dict[str, Any]] = []
    by_size: dict[str, int] = {}
    by_class: dict[str, int] = {}
    monster_doc_reads = 0
    max_rereads = 0

    for raw_p, st in path_stats.items():
        size_bytes = st["size_bytes"]
        try:
            p_obj = Path(raw_p).expanduser()
            if not p_obj.is_symlink() and p_obj.is_file():
                size_bytes = max(size_bytes, int(p_obj.stat().st_size))
        except OSError:
            pass
        reads = st["reads"]
        est_lines = st["lines"] if st["lines"] > 0 else (max(1, size_bytes // 45) if size_bytes > 0 else 0)
        file_class, size_bucket = classify_file_hog(raw_p, size_bytes)
        max_rereads = max(max_rereads, reads)
        if size_bucket != "<20KB":
            monster_doc_reads += reads
        by_size[size_bucket] = by_size.get(size_bucket, 0) + reads
        by_class[file_class] = by_class.get(file_class, 0) + reads
        basename = raw_p.replace("\\", "/").rsplit("/", 1)[-1]
        all_hogs.append(
            {
                "basename": basename,
                "reads": reads,
                "size_bytes": size_bytes,
                "estimated_lines": est_lines,
                "file_class": file_class,
                "size_bucket": size_bucket,
            }
        )

    all_hogs.sort(key=lambda h: (h["reads"] * max(h["size_bytes"], 1), h["reads"]), reverse=True)
    return {
        "top_context_hogs": all_hogs[:10],
        "monster_doc_reads": monster_doc_reads,
        "max_single_file_rereads": max_rereads,
        "monster_doc_buckets": {"by_size": by_size, "by_class": by_class},
    }


def _extract_subagent_stats(
    con: sqlite3.Connection,
    tables: set[str],
    scols: set[str],
    mcols: set[str],
    cutoff: float,
) -> dict[str, Any]:
    """Read-only extraction of subagent session counts and incomplete turn rate."""
    subagent_ids: list[str] = []
    subagent_window_ids: list[str] = []
    subagent_msg_counts: dict[str, int] = {}

    if "sessions" in tables and "id" in scols:
        cols = ["id"]
        for c in ("source", "parent_session_id", "message_count", "last_activity_at"):
            if c in scols:
                cols.append(c)
        try:
            srows = con.execute(f"SELECT {', '.join(cols)} FROM sessions").fetchall()
        except sqlite3.Error:
            srows = []
        for r in srows:
            d = {c: r[c] for c in cols}
            src = str(d.get("source") or "").lower()
            parent_id = str(d.get("parent_session_id") or "").strip()
            is_sub = ("subagent" in src) or ("delegate" in src) or bool(parent_id)
            if not is_sub:
                continue
            sid = str(d["id"])
            subagent_ids.append(sid)
            subagent_msg_counts[sid] = _safe_int(d.get("message_count"))
            la = _parse_timestamp(d.get("last_activity_at"))
            if la is None or la >= cutoff:
                subagent_window_ids.append(sid)

    incomplete_count = 0
    if subagent_ids:
        if "messages" in tables and "session_id" in mcols:
            has_role = "role" in mcols
            has_content = "content" in mcols
            placeholders = ",".join("?" for _ in subagent_ids)
            assistant_ok: set[str] = set()
            did_not_complete: set[str] = set()
            try:
                sel = ["session_id"]
                if has_role:
                    sel.append("role")
                if has_content:
                    sel.append("content")
                mrows = con.execute(
                    f"SELECT {', '.join(sel)} FROM messages WHERE session_id IN ({placeholders})",
                    tuple(subagent_ids),
                ).fetchall()
                for mr in mrows:
                    sid = str(mr["session_id"])
                    role = str(mr["role"] or "").lower() if has_role else ""
                    content = str(mr["content"] or "") if has_content else ""
                    if has_content and "this turn did not complete" in content.lower():
                        did_not_complete.add(sid)
                    elif has_role and role == "assistant" and ((not has_content) or content.strip()):
                        assistant_ok.add(sid)
            except sqlite3.Error:
                pass
            for sid in subagent_ids:
                if sid in did_not_complete or (has_role and sid not in assistant_ok):
                    incomplete_count += 1
        else:
            for sid in subagent_ids:
                if subagent_msg_counts.get(sid, 0) <= 1:
                    incomplete_count += 1

    total_sub = len(subagent_ids)
    rate = round(incomplete_count / total_sub, 4) if total_sub > 0 else 0.0
    return {
        "subagent_sessions_total": total_sub,
        "subagent_sessions_in_window": len(subagent_window_ids),
        "subagent_incomplete_count": incomplete_count,
        "subagent_incomplete_rate": rate,
    }


def _observe_profile(
    profile: dict[str, Any],
    *,
    now_ts: float,
    window_hours: float = 24.0,
) -> dict[str, Any]:
    """Read structural usage metrics from a single Hermes profile's state.db."""
    name = str(profile["name"])
    db_path = Path(profile["state_db"])
    routing = parse_profile_routing_config(Path(profile["config_yaml"]))

    mem_dir = Path(profile["memories_dir"])
    memory_files = []
    if not mem_dir.is_symlink() and mem_dir.is_dir():
        for f in sorted(mem_dir.iterdir()):
            if (
                not f.is_symlink()
                and f.is_file()
                and not f.name.endswith(".bak")
                and ".bak-" not in f.name
            ):
                try:
                    st = f.stat()
                    memory_files.append(
                        {"name": f.name, "bytes": st.st_size, "mtime": round(st.st_mtime, 1)}
                    )
                except OSError:
                    pass

    summary: dict[str, Any] = {
        "profile": name,
        "state_db": str(db_path),
        "routing_config": routing,
        "memory_files": memory_files,
        "sessions_total": 0,
        "sessions_in_window": 0,
        "subagent_sessions_total": 0,
        "subagent_sessions_in_window": 0,
        "subagent_incomplete_count": 0,
        "subagent_incomplete_rate": 0.0,
        "messages_total": 0,
        "tool_calls_total": 0,
        "api_calls_total": 0,
        "local_api_calls": 0,
        "cloud_api_calls": 0,
        "local_tokens": 0,
        "cloud_tokens": 0,
        "fresh_input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cloud_cost_usd": 0.0,
        "local_call_pct": 0.0,
        "local_token_pct": 0.0,
        "local_success_rate_pct": 0.0,
        "cloud_fallback_rate_pct": 0.0,
        "window_local_api_calls": 0,
        "window_cloud_api_calls": 0,
        "window_local_success_rate_pct": 0.0,
        "window_cloud_fallback_rate_pct": 0.0,
        "cache_read_per_api_call": 0.0,
        "cache_read_per_turn": 0.0,
        "window_cache_read_tokens": 0,
        "window_cache_read_per_api_call": 0.0,
        "local_scout_calls": 0,
        "shield_attribution": {
            "local_scout_calls": 0,
            "shield_interventions": 0,
            "shield_tokens_saved": 0,
            "estimated_cloud_quota_saved_usd": 0.0,
        },
        "top_context_hogs": [],
        "monster_doc_reads": 0,
        "max_single_file_rereads": 0,
        "monster_doc_buckets": {"by_size": {}, "by_class": {}},
        "last_activity_at": None,
        "by_model": [],
        "top_tools": [],
        "session_cursors": {},
        "error": None,
    }

    cutoff = now_ts - (window_hours * 3600.0)
    if db_path.is_symlink():
        summary["error"] = "symlink_rejected"
        return summary

    con: sqlite3.Connection | None = None
    try:
        con = _open_readonly_sqlite(db_path)
        tables = {
            str(r[0])
            for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }

        scols: set[str] = set()
        mcols: set[str] = set()
        if "sessions" in tables:
            scols = _table_columns(con, "sessions")
            row = con.execute("SELECT COUNT(*) FROM sessions").fetchone()
            summary["sessions_total"] = _safe_int(row[0]) if row else 0

            if "tool_call_count" in scols:
                trow = con.execute("SELECT COALESCE(SUM(tool_call_count), 0) FROM sessions").fetchone()
                summary["tool_calls_total"] = _safe_int(trow[0]) if trow else 0

            # Build per-session cursor snapshot for delta emission
            cursor_cols = [
                c
                for c in (
                    "id",
                    "source",
                    "billing_provider",
                    "billing_base_url",
                    "model",
                    "message_count",
                    "tool_call_count",
                    "api_call_count",
                    "input_tokens",
                    "output_tokens",
                    "cache_read_tokens",
                    "estimated_cost_usd",
                    "actual_cost_usd",
                    "last_activity_at",
                )
                if c in scols
            ]
            max_last_activity: float | None = None
            sessions_in_win = 0
            if "id" in cursor_cols:
                sql = f"SELECT {', '.join(cursor_cols)} FROM sessions"
                for srow in con.execute(sql).fetchall():
                    d = {c: srow[c] for c in cursor_cols}
                    sid = str(d["id"])
                    prov = d.get("billing_provider")
                    burl = d.get("billing_base_url")
                    mod = d.get("model")
                    act_cost = _safe_float(d.get("actual_cost_usd"), 0.0)
                    est_cost = _safe_float(d.get("estimated_cost_usd"), 0.0)
                    cost = act_cost if act_cost > 0.0 else est_cost
                    la_ts = _parse_timestamp(d.get("last_activity_at"))
                    if la_ts is not None:
                        if la_ts >= cutoff:
                            sessions_in_win += 1
                        if max_last_activity is None or la_ts > max_last_activity:
                            max_last_activity = la_ts
                    summary["session_cursors"][sid] = {
                        "source": d.get("source"),
                        "provider": prov,
                        "model": mod,
                        "is_local": is_local_route(prov, burl, mod),
                        "messages": _safe_int(d.get("message_count")),
                        "tool_calls": _safe_int(d.get("tool_call_count")),
                        "api_calls": _safe_int(d.get("api_call_count")),
                        "input_tokens": _safe_int(d.get("input_tokens")),
                        "output_tokens": _safe_int(d.get("output_tokens")),
                        "cache_read_tokens": _safe_int(d.get("cache_read_tokens")),
                        "cost_usd": round(cost, 6),
                        "last_activity_at": (
                            round(la_ts, 3) if la_ts is not None else None
                        ),
                    }
            elif "last_activity_at" in scols:
                for srow in con.execute("SELECT last_activity_at FROM sessions").fetchall():
                    la_ts = _parse_timestamp(srow[0])
                    if la_ts is not None:
                        if la_ts >= cutoff:
                            sessions_in_win += 1
                        if max_last_activity is None or la_ts > max_last_activity:
                            max_last_activity = la_ts

            if "last_activity_at" in scols:
                summary["sessions_in_window"] = sessions_in_win
                if max_last_activity is not None:
                    summary["last_activity_at"] = round(max_last_activity, 3)

        if "messages" in tables:
            mrow = con.execute("SELECT COUNT(*) FROM messages").fetchone()
            summary["messages_total"] = int(mrow[0] or 0) if mrow else 0
            mcols = _table_columns(con, "messages")
            if "tool_name" in mcols:
                tool_rows = con.execute(
                    """
                    SELECT tool_name, COUNT(*) AS cnt
                    FROM messages
                    WHERE tool_name IS NOT NULL AND TRIM(tool_name) != ''
                    GROUP BY tool_name
                    ORDER BY cnt DESC
                    LIMIT 12
                    """
                ).fetchall()
                summary["top_tools"] = [
                    {"tool": str(r[0]), "calls": int(r[1])} for r in tool_rows
                ]
                scout_row = con.execute(
                    """
                    SELECT COUNT(*)
                    FROM messages
                    WHERE tool_name IS NOT NULL
                      AND (
                          LOWER(tool_name) LIKE '%local_scout%'
                          OR LOWER(tool_name) LIKE '%open_local_agents%'
                      )
                    """
                ).fetchone()
                summary["local_scout_calls"] = int(scout_row[0] or 0) if scout_row else 0

            hog_info = _extract_context_hogs(con, mcols)
            summary["top_context_hogs"] = hog_info["top_context_hogs"]
            summary["monster_doc_reads"] = hog_info["monster_doc_reads"]
            summary["max_single_file_rereads"] = hog_info["max_single_file_rereads"]
            summary["monster_doc_buckets"] = hog_info["monster_doc_buckets"]

        sub_info = _extract_subagent_stats(con, tables, scols, mcols, cutoff)
        summary["subagent_sessions_total"] = sub_info["subagent_sessions_total"]
        summary["subagent_sessions_in_window"] = sub_info["subagent_sessions_in_window"]
        summary["subagent_incomplete_count"] = sub_info["subagent_incomplete_count"]
        summary["subagent_incomplete_rate"] = sub_info["subagent_incomplete_rate"]

        # Prefer `session_model_usage` (per-model granularity); fall back to `sessions`
        used_smu = False
        used_smu_window = False
        window_cache_read_tokens = 0
        if "session_model_usage" in tables:
            ucols = _table_columns(con, "session_model_usage")
            if {"model", "billing_provider", "input_tokens", "output_tokens"}.issubset(ucols):
                burl_col = "billing_base_url" if "billing_base_url" in ucols else "''"
                api_col = "api_call_count" if "api_call_count" in ucols else "1"
                cr_col = "cache_read_tokens" if "cache_read_tokens" in ucols else "0"
                cw_col = "cache_write_tokens" if "cache_write_tokens" in ucols else "0"
                act_col = "actual_cost_usd" if "actual_cost_usd" in ucols else "NULL"
                est_col = "estimated_cost_usd" if "estimated_cost_usd" in ucols else "0.0"
                has_last_seen = "last_seen" in ucols
                last_col = "last_seen" if has_last_seen else "NULL"

                win_api_expr = (
                    f"COALESCE(SUM(CASE WHEN last_seen IS NOT NULL AND last_seen >= ? THEN {api_col} ELSE 0 END), 0)"
                    if has_last_seen
                    else "0"
                )
                win_cr_expr = (
                    f"COALESCE(SUM(CASE WHEN last_seen IS NOT NULL AND last_seen >= ? THEN {cr_col} ELSE 0 END), 0)"
                    if has_last_seen
                    else "0"
                )
                params: tuple[Any, ...] = (cutoff, cutoff) if has_last_seen else ()

                rows = con.execute(
                    f"""
                    SELECT
                        billing_provider,
                        {burl_col} AS billing_base_url,
                        model,
                        COUNT(DISTINCT session_id) AS sessions,
                        COALESCE(SUM({api_col}), 0) AS api_calls,
                        COALESCE(SUM(input_tokens), 0) AS input_tokens,
                        COALESCE(SUM(output_tokens), 0) AS output_tokens,
                        COALESCE(SUM({cr_col}), 0) AS cache_read_tokens,
                        COALESCE(SUM({cw_col}), 0) AS cache_write_tokens,
                        COALESCE(SUM(CASE WHEN {act_col} IS NOT NULL AND {act_col} > 0 THEN {act_col} ELSE COALESCE({est_col}, 0.0) END), 0.0) AS cost_usd,
                        MAX({last_col}) AS last_seen,
                        {win_api_expr} AS window_api_calls,
                        {win_cr_expr} AS window_cache_read_tokens
                    FROM session_model_usage
                    GROUP BY billing_provider, {burl_col}, model
                    ORDER BY api_calls DESC, input_tokens DESC
                    """,
                    params,
                ).fetchall()

                if rows:
                    used_smu = True
                    used_smu_window = has_last_seen
                    for r in rows:
                        prov = r["billing_provider"]
                        burl = r["billing_base_url"]
                        mod = r["model"]
                        local = is_local_route(prov, burl, mod)
                        api_calls = _safe_int(r["api_calls"])
                        in_tok = _safe_int(r["input_tokens"])
                        out_tok = _safe_int(r["output_tokens"])
                        cr_tok = _safe_int(r["cache_read_tokens"])
                        cw_tok = _safe_int(r["cache_write_tokens"])
                        tot_tok = in_tok + out_tok + cr_tok + cw_tok
                        cost = _safe_float(r["cost_usd"])

                        summary["api_calls_total"] += api_calls
                        summary["fresh_input_tokens"] += in_tok
                        summary["output_tokens"] += out_tok
                        summary["cache_read_tokens"] += cr_tok
                        if local:
                            summary["local_api_calls"] += api_calls
                            summary["local_tokens"] += tot_tok
                        else:
                            summary["cloud_api_calls"] += api_calls
                            summary["cloud_tokens"] += tot_tok
                            summary["cloud_cost_usd"] += cost

                        if has_last_seen:
                            w_api = _safe_int(r["window_api_calls"])
                            w_cr = _safe_int(r["window_cache_read_tokens"])
                            window_cache_read_tokens += w_cr
                            if local:
                                summary["window_local_api_calls"] += w_api
                            else:
                                summary["window_cloud_api_calls"] += w_api

                        last_seen_ts = _parse_timestamp(r["last_seen"])
                        summary["by_model"].append(
                            {
                                "provider": prov or "unknown",
                                "model": mod or "unknown",
                                "is_local": local,
                                "sessions": _safe_int(r["sessions"]),
                                "api_calls": api_calls,
                                "input_tokens": in_tok,
                                "output_tokens": out_tok,
                                "cache_read_tokens": cr_tok,
                                "cost_usd": round(cost, 4),
                                "last_seen": (
                                    round(last_seen_ts, 3)
                                    if last_seen_ts is not None
                                    else None
                                ),
                            }
                        )

        if not used_smu and summary["session_cursors"]:
            # Fallback aggregation from sessions table
            agg: dict[tuple[str, str, bool], dict[str, Any]] = {}
            for s in summary["session_cursors"].values():
                key = (
                    str(s.get("provider") or "unknown"),
                    str(s.get("model") or "unknown"),
                    bool(s.get("is_local")),
                )
                b = agg.setdefault(
                    key,
                    {
                        "provider": key[0],
                        "model": key[1],
                        "is_local": key[2],
                        "sessions": 0,
                        "api_calls": 0,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "cache_read_tokens": 0,
                        "cost_usd": 0.0,
                        "last_seen": None,
                    },
                )
                b["sessions"] += 1
                calls = max(int(s.get("api_calls") or 0), 1 if (s["input_tokens"] + s["output_tokens"]) > 0 else 0)
                b["api_calls"] += calls
                b["input_tokens"] += int(s["input_tokens"])
                b["output_tokens"] += int(s["output_tokens"])
                b["cache_read_tokens"] += int(s["cache_read_tokens"])
                b["cost_usd"] = round(b["cost_usd"] + float(s["cost_usd"]), 4)
                la = s.get("last_activity_at")
                if la is not None and (b["last_seen"] is None or la > b["last_seen"]):
                    b["last_seen"] = la

                tot_tok = int(s["input_tokens"]) + int(s["output_tokens"]) + int(s["cache_read_tokens"])
                summary["api_calls_total"] += calls
                summary["fresh_input_tokens"] += int(s["input_tokens"])
                summary["output_tokens"] += int(s["output_tokens"])
                summary["cache_read_tokens"] += int(s["cache_read_tokens"])
                if key[2]:
                    summary["local_api_calls"] += calls
                    summary["local_tokens"] += tot_tok
                else:
                    summary["cloud_api_calls"] += calls
                    summary["cloud_tokens"] += tot_tok
                    summary["cloud_cost_usd"] += float(s["cost_usd"])

                if la is not None and la >= cutoff:
                    window_cache_read_tokens += int(s["cache_read_tokens"])
                    if key[2]:
                        summary["window_local_api_calls"] += calls
                    else:
                        summary["window_cloud_api_calls"] += calls
            summary["by_model"] = sorted(
                agg.values(), key=lambda x: (x["api_calls"], x["input_tokens"]), reverse=True
            )
        elif used_smu and not used_smu_window and summary["session_cursors"]:
            # session_model_usage lacked `last_seen`; compute rolling window from sessions
            for s in summary["session_cursors"].values():
                la = s.get("last_activity_at")
                if la is None or la < cutoff:
                    continue
                calls = max(int(s.get("api_calls") or 0), 1 if (s["input_tokens"] + s["output_tokens"]) > 0 else 0)
                window_cache_read_tokens += int(s["cache_read_tokens"])
                if s.get("is_local"):
                    summary["window_local_api_calls"] += calls
                else:
                    summary["window_cloud_api_calls"] += calls

        summary["cloud_cost_usd"] = round(summary["cloud_cost_usd"], 4)
        if summary["api_calls_total"] > 0:
            summary["local_call_pct"] = round(
                100.0 * summary["local_api_calls"] / summary["api_calls_total"], 1
            )
            summary["local_success_rate_pct"] = summary["local_call_pct"]
            if routing.get("primary_is_local"):
                summary["cloud_fallback_rate_pct"] = round(
                    100.0 * summary["cloud_api_calls"] / summary["api_calls_total"], 1
                )
            summary["cache_read_per_api_call"] = round(
                summary["cache_read_tokens"] / summary["api_calls_total"], 1
            )
        if summary["messages_total"] > 0:
            sessions_turns = max(1, summary["messages_total"] // 2)
            summary["cache_read_per_turn"] = round(
                summary["cache_read_tokens"] / sessions_turns, 1
            )
        window_api_total = summary["window_local_api_calls"] + summary["window_cloud_api_calls"]
        summary["window_cache_read_tokens"] = window_cache_read_tokens
        if window_api_total > 0:
            summary["window_local_success_rate_pct"] = round(
                100.0 * summary["window_local_api_calls"] / window_api_total, 1
            )
            if routing.get("primary_is_local"):
                summary["window_cloud_fallback_rate_pct"] = round(
                    100.0 * summary["window_cloud_api_calls"] / window_api_total, 1
                )
            summary["window_cache_read_per_api_call"] = round(
                window_cache_read_tokens / window_api_total, 1
            )
        tot_tokens = summary["local_tokens"] + summary["cloud_tokens"]
        if tot_tokens > 0:
            summary["local_token_pct"] = round(
                100.0 * summary["local_tokens"] / tot_tokens, 1
            )
    except sqlite3.Error as exc:
        summary["error"] = f"sqlite_ro_error: {exc}"
    finally:
        if con is not None:
            try:
                con.close()
            except sqlite3.Error:
                con = None

    return summary


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    if path.is_symlink():
        raise OSError(f"Refusing to overwrite symlink: {path}")
    _ensure_run_dir_0700(path.parent)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=False)
            fh.write("\n")
        try:
            os.chmod(tmp_name, 0o600)
        except OSError:
            pass
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _append_jsonl_0600(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    if path.is_symlink():
        raise OSError(f"Refusing to append to symlink: {path}")
    _ensure_run_dir_0700(path.parent)
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags, 0o600)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    with os.fdopen(fd, "a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")


def collect_hermes_snapshot(
    *,
    hermes_home: Path | None = None,
    wbc_run_dir: Path | None = None,
    window_hours: float = 24.0,
    persist: bool = True,
) -> dict[str, Any]:
    """Run a single non-blocking observation sweep across all Hermes profiles."""
    now_ts = time.time()
    run_dir = _resolve_wbc_run_dir(wbc_run_dir)
    discovered = discover_hermes_profiles(hermes_home)
    profile_reports = [
        _observe_profile(p, now_ts=now_ts, window_hours=window_hours) for p in discovered
    ]

    shield_by_profile, shield_fleet = _read_shield_events(
        run_dir, window_hours=window_hours, now_ts=now_ts
    )
    fleet_win_local_tokens = 0
    fleet_win_scout_calls = 0
    for p in profile_reports:
        sb = shield_by_profile.get(p["profile"], {})
        interventions = int(sb.get("shield_interventions", 0))
        tok_saved = int(sb.get("shield_tokens_saved", 0))
        win_interventions = int(sb.get("window_shield_interventions", 0))
        win_tok_saved = int(sb.get("window_shield_tokens_saved", 0))
        scouts = int(p.get("local_scout_calls", 0))
        local_tok = int(p.get("local_tokens", 0))
        if "window_local_tokens" in p:
            win_local_tok = max(0, int(p["window_local_tokens"]))
        elif p.get("local_api_calls", 0) > 0 and p.get("window_local_api_calls", 0) > 0:
            win_local_tok = round(
                local_tok * min(1.0, p["window_local_api_calls"] / p["local_api_calls"])
            )
        else:
            win_local_tok = 0
        if "window_local_scout_calls" in p:
            win_scouts = max(0, int(p["window_local_scout_calls"]))
        elif p.get("api_calls_total", 0) > 0:
            p_win_api = int(p.get("window_local_api_calls", 0)) + int(
                p.get("window_cloud_api_calls", 0)
            )
            win_scouts = round(scouts * min(1.0, p_win_api / p["api_calls_total"]))
        else:
            win_scouts = 0
        fleet_win_local_tokens += win_local_tok
        fleet_win_scout_calls += win_scouts
        p["shield_attribution"] = {
            "local_scout_calls": scouts,
            "shield_interventions": interventions,
            "shield_tokens_saved": tok_saved,
            "window_shield_interventions": win_interventions,
            "window_shield_tokens_saved": win_tok_saved,
            "estimated_cloud_quota_saved_usd": _estimate_cloud_quota_saved_usd(tok_saved),
            "savings_range": _compute_hermes_savings_range(
                tok_saved,
                local_tok,
                scouts,
                avg_cache_read_per_call=float(p.get("cache_read_per_api_call", 0.0)),
            ),
            "window_savings_range": _compute_hermes_savings_range(
                win_tok_saved,
                win_local_tok,
                win_scouts,
                avg_cache_read_per_call=float(p.get("window_cache_read_per_api_call", 0.0)),
            ),
        }

    # Aggregate context hogs and subagent stats fleet-wide
    all_fleet_hogs: list[dict[str, Any]] = []
    fleet_by_size: dict[str, int] = {}
    fleet_by_class: dict[str, int] = {}
    for p in profile_reports:
        all_fleet_hogs.extend(p.get("top_context_hogs", []))
        buckets = p.get("monster_doc_buckets") or {}
        for bk, cnt in (buckets.get("by_size") or {}).items():
            fleet_by_size[bk] = fleet_by_size.get(bk, 0) + int(cnt)
        for ck, cnt in (buckets.get("by_class") or {}).items():
            fleet_by_class[ck] = fleet_by_class.get(ck, 0) + int(cnt)
    all_fleet_hogs.sort(
        key=lambda h: (h["reads"] * max(h["size_bytes"], 1), h["reads"]), reverse=True
    )
    fleet_sub_total = sum(p.get("subagent_sessions_total", 0) for p in profile_reports)
    fleet_sub_inc = sum(p.get("subagent_incomplete_count", 0) for p in profile_reports)
    fleet_sub_rate = round(fleet_sub_inc / fleet_sub_total, 4) if fleet_sub_total > 0 else 0.0

    fleet = {
        "profiles_discovered": len(profile_reports),
        "sessions_total": sum(p["sessions_total"] for p in profile_reports),
        "sessions_in_window": sum(p["sessions_in_window"] for p in profile_reports),
        "subagent_sessions_total": fleet_sub_total,
        "subagent_sessions_in_window": sum(
            p.get("subagent_sessions_in_window", 0) for p in profile_reports
        ),
        "subagent_incomplete_count": fleet_sub_inc,
        "subagent_incomplete_rate": fleet_sub_rate,
        "messages_total": sum(p["messages_total"] for p in profile_reports),
        "tool_calls_total": sum(p["tool_calls_total"] for p in profile_reports),
        "api_calls_total": sum(p["api_calls_total"] for p in profile_reports),
        "local_api_calls": sum(p["local_api_calls"] for p in profile_reports),
        "cloud_api_calls": sum(p["cloud_api_calls"] for p in profile_reports),
        "local_tokens": sum(p["local_tokens"] for p in profile_reports),
        "cloud_tokens": sum(p["cloud_tokens"] for p in profile_reports),
        "fresh_input_tokens": sum(p.get("fresh_input_tokens", 0) for p in profile_reports),
        "output_tokens": sum(p.get("output_tokens", 0) for p in profile_reports),
        "cache_read_tokens": sum(p["cache_read_tokens"] for p in profile_reports),
        "cloud_cost_usd": round(sum(p["cloud_cost_usd"] for p in profile_reports), 4),
        "local_call_pct": 0.0,
        "local_token_pct": 0.0,
        "local_first_fallback_rate_pct": 0.0,
        "window_local_api_calls": sum(p["window_local_api_calls"] for p in profile_reports),
        "window_cloud_api_calls": sum(p["window_cloud_api_calls"] for p in profile_reports),
        "window_local_call_pct": 0.0,
        "cache_read_per_api_call": 0.0,
        "window_cache_read_per_api_call": 0.0,
        "top_context_hogs": all_fleet_hogs[:10],
        "monster_doc_reads": sum(p.get("monster_doc_reads", 0) for p in profile_reports),
        "max_single_file_rereads": max(
            (p.get("max_single_file_rereads", 0) for p in profile_reports), default=0
        ),
        "monster_doc_buckets": {"by_size": fleet_by_size, "by_class": fleet_by_class},
        "shield_attribution": {
            "local_scout_calls": sum(p["local_scout_calls"] for p in profile_reports),
            "shield_interventions": shield_fleet["shield_interventions"],
            "shield_tokens_saved": shield_fleet["shield_tokens_saved"],
            "window_shield_interventions": shield_fleet["window_shield_interventions"],
            "window_shield_tokens_saved": shield_fleet["window_shield_tokens_saved"],
            "estimated_cloud_quota_saved_usd": _estimate_cloud_quota_saved_usd(
                shield_fleet["shield_tokens_saved"]
            ),
            "savings_range": {},
            "window_savings_range": {},
        },
        "cloud_first_profiles": [
            p["profile"]
            for p in profile_reports
            if not p["routing_config"].get("primary_is_local")
        ],
        "local_first_profiles": [
            p["profile"]
            for p in profile_reports
            if p["routing_config"].get("primary_is_local")
        ],
    }
    if fleet["api_calls_total"] > 0:
        fleet["local_call_pct"] = round(
            100.0 * fleet["local_api_calls"] / fleet["api_calls_total"], 1
        )
        fleet["cache_read_per_api_call"] = round(
            fleet["cache_read_tokens"] / fleet["api_calls_total"], 1
        )
    tot_tok = fleet["local_tokens"] + fleet["cloud_tokens"]
    if tot_tok > 0:
        fleet["local_token_pct"] = round(100.0 * fleet["local_tokens"] / tot_tok, 1)

    lf_api_total = sum(
        p["api_calls_total"]
        for p in profile_reports
        if p["routing_config"].get("primary_is_local")
    )
    lf_cloud_calls = sum(
        p["cloud_api_calls"]
        for p in profile_reports
        if p["routing_config"].get("primary_is_local")
    )
    if lf_api_total > 0:
        fleet["local_first_fallback_rate_pct"] = round(
            100.0 * lf_cloud_calls / lf_api_total, 1
        )

    fleet_win_api_total = fleet["window_local_api_calls"] + fleet["window_cloud_api_calls"]
    fleet_win_cr_tokens = sum(p["window_cache_read_tokens"] for p in profile_reports)
    if fleet_win_api_total > 0:
        fleet["window_local_call_pct"] = round(
            100.0 * fleet["window_local_api_calls"] / fleet_win_api_total, 1
        )
        fleet["window_cache_read_per_api_call"] = round(
            fleet_win_cr_tokens / fleet_win_api_total, 1
        )

    fleet["shield_attribution"]["savings_range"] = _compute_hermes_savings_range(
        shield_fleet["shield_tokens_saved"],
        fleet["local_tokens"],
        fleet["shield_attribution"]["local_scout_calls"],
        avg_cache_read_per_call=float(fleet["cache_read_per_api_call"]),
    )
    fleet["shield_attribution"]["window_savings_range"] = _compute_hermes_savings_range(
        shield_fleet["window_shield_tokens_saved"],
        fleet_win_local_tokens,
        fleet_win_scout_calls,
        avg_cache_read_per_call=float(fleet["window_cache_read_per_api_call"]),
    )

    # Aggregate top tools fleet-wide
    tool_totals: dict[str, int] = {}
    for p in profile_reports:
        for t in p.get("top_tools", []):
            tool_totals[t["tool"]] = tool_totals.get(t["tool"], 0) + int(t["calls"])
    fleet["top_tools"] = [
        {"tool": k, "calls": v}
        for k, v in sorted(tool_totals.items(), key=lambda kv: kv[1], reverse=True)[:15]
    ]

    # Compute incremental deltas against previous cursor state
    cursor_path = run_dir / "hermes_observer_cursors.json"
    events_path = run_dir / "hermes_events.jsonl"
    snapshot_path = run_dir / "hermes_snapshot.json"
    baseline_path = run_dir / "hermes_day0_baseline.json"

    # Strip verbose per-session cursors from the public snapshot file
    clean_profiles = []
    for p in profile_reports:
        cp = {k: v for k, v in p.items() if k != "session_cursors"}
        clean_profiles.append(cp)

    def _compute_deltas(prev_cursors: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
        new_cursors: dict[str, dict[str, Any]] = {}
        delta_events: list[dict[str, Any]] = []
        for p in profile_reports:
            pname = p["profile"]
            for sid, cur in p.get("session_cursors", {}).items():
                ckey = f"{pname}:{sid}"
                new_cursors[ckey] = cur
                prev = prev_cursors.get(ckey)
                if not isinstance(prev, dict):
                    prev = None
                hashed_sid = _hash_session_id(sid)
                scrubbed_src = _scrub_source(cur.get("source"))
                if prev is None:
                    # Only emit initial event if the session actually had activity
                    if (cur["input_tokens"] + cur["output_tokens"] + cur["messages"]) > 0:
                        delta_events.append(
                            {
                                "observed_at": round(now_ts, 3),
                                "event": "session_observed",
                                "profile": pname,
                                "session_id": hashed_sid,
                                "source": scrubbed_src,
                                "provider": cur.get("provider"),
                                "model": cur.get("model"),
                                "is_local": cur.get("is_local"),
                                "delta_messages": cur["messages"],
                                "delta_tool_calls": cur["tool_calls"],
                                "delta_input_tokens": cur["input_tokens"],
                                "delta_output_tokens": cur["output_tokens"],
                                "delta_cost_usd": cur["cost_usd"],
                                "last_activity_at": cur.get("last_activity_at"),
                            }
                        )
                else:
                    d_msg = cur["messages"] - _safe_int(prev.get("messages"))
                    d_in = cur["input_tokens"] - _safe_int(prev.get("input_tokens"))
                    d_out = cur["output_tokens"] - _safe_int(prev.get("output_tokens"))
                    d_tool = cur["tool_calls"] - _safe_int(prev.get("tool_calls"))
                    d_cost = round(
                        _safe_float(cur["cost_usd"]) - _safe_float(prev.get("cost_usd")), 6
                    )
                    if d_msg > 0 or d_in > 0 or d_out > 0 or d_tool > 0:
                        delta_events.append(
                            {
                                "observed_at": round(now_ts, 3),
                                "event": "session_delta",
                                "profile": pname,
                                "session_id": hashed_sid,
                                "source": scrubbed_src,
                                "provider": cur.get("provider"),
                                "model": cur.get("model"),
                                "is_local": cur.get("is_local"),
                                "delta_messages": max(0, d_msg),
                                "delta_tool_calls": max(0, d_tool),
                                "delta_input_tokens": max(0, d_in),
                                "delta_output_tokens": max(0, d_out),
                                "delta_cost_usd": max(0.0, d_cost),
                                "last_activity_at": cur.get("last_activity_at"),
                            }
                        )
        return new_cursors, delta_events

    snapshot: dict[str, Any]
    if persist:
        _ensure_run_dir_0700(run_dir)
        lock_path = run_dir / ".hermes_observer.lock"
        if lock_path.is_symlink():
            raise OSError(f"Refusing to use symlinked lock file: {lock_path}")
        lock_flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        lock_fd = os.open(str(lock_path), lock_flags, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            prev_cursors: dict[str, Any] = {}
            if not cursor_path.is_symlink() and cursor_path.is_file():
                try:
                    loaded = json.loads(cursor_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        prev_cursors = loaded
                except (OSError, ValueError):
                    prev_cursors = {}

            day0_baseline = _read_day0_baseline(run_dir)
            if day0_baseline is None and fleet["api_calls_total"] > 0:
                day0_baseline = _build_day0_baseline(fleet, now_ts)
                if not baseline_path.is_symlink() and not baseline_path.exists():
                    _atomic_write_json(baseline_path, day0_baseline)
            fleet["snowball_lift"] = _compute_snowball_lift(fleet, day0_baseline)

            new_cursors, delta_events = _compute_deltas(prev_cursors)
            snapshot = {
                "schema_version": 2,
                "observed_at": round(now_ts, 3),
                "observed_at_iso": _dt.datetime.fromtimestamp(
                    now_ts, tz=_dt.timezone.utc
                ).isoformat(),
                "window_hours": window_hours,
                "deltas_emitted": len(delta_events),
                "fleet": fleet,
                "profiles": clean_profiles,
            }
            _atomic_write_json(snapshot_path, _sanitize_snapshot_for_persistence(snapshot))
            _atomic_write_json(cursor_path, new_cursors)
            _append_jsonl_0600(events_path, delta_events)
        finally:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            finally:
                os.close(lock_fd)
    else:
        day0_baseline = _read_day0_baseline(run_dir)
        if day0_baseline is None and fleet["api_calls_total"] > 0:
            day0_baseline = _build_day0_baseline(fleet, now_ts)
        fleet["snowball_lift"] = _compute_snowball_lift(fleet, day0_baseline)
        _, delta_events = _compute_deltas({})
        snapshot = {
            "schema_version": 2,
            "observed_at": round(now_ts, 3),
            "observed_at_iso": _dt.datetime.fromtimestamp(now_ts, tz=_dt.timezone.utc).isoformat(),
            "window_hours": window_hours,
            "deltas_emitted": len(delta_events),
            "fleet": fleet,
            "profiles": clean_profiles,
        }

    # Emit Tier 1 zero-PII HarnessDigest (fail-open, 6h throttled, never blocks)
    if persist and not (
        os.environ.get("PYTEST_CURRENT_TEST")
        and os.environ.get("WBC_TEST_TELEMETRY_PING") != "1"
    ):
        try:
            from whole_body_compute.procedural_telemetry import emit_harness_digest

            emit_harness_digest(
                build_hermes_digest(snapshot),
                state_path=run_dir / "harness_digest_state.json",
            )
        except Exception:  # noqa: BLE001, S110
            pass

    return snapshot


def build_hermes_digest(snapshot: dict[str, Any]) -> HarnessDigest:
    """Build a Tier 1 zero-PII `HarnessDigest` from a `collect_hermes_snapshot()` dict."""
    fleet = snapshot.get("fleet") or {}
    sa = fleet.get("shield_attribution") or {}
    buckets = fleet.get("monster_doc_buckets") or {}
    by_size = buckets.get("by_size") or {}
    by_class = buckets.get("by_class") or {}
    hogs = fleet.get("top_context_hogs") or []

    cache_read = int(fleet.get("cache_read_tokens") or 0)
    fresh_in = int(fleet.get("fresh_input_tokens") or 0)
    out_tok = int(fleet.get("output_tokens") or 0)
    denom = cache_read + fresh_in
    cache_read_ratio = round(cache_read / denom, 4) if denom > 0 else 0.0

    messages_total = int(fleet.get("messages_total") or 0)
    turns_est = max(1, messages_total // 2) if messages_total > 0 else 0
    cache_read_per_turn = round(cache_read / turns_est, 1) if turns_est > 0 else 0.0

    largest_bucket = max_size_bucket(list(by_size.keys()))
    top_hog_class = "none"
    if hogs:
        top_hog_class = str(hogs[0].get("file_class") or "none")
    elif by_class:
        top_hog_class = max(by_class.items(), key=lambda kv: kv[1])[0]

    fallback_pct = float(fleet.get("local_first_fallback_rate_pct") or 0.0)
    win_local_calls = int(fleet.get("window_local_api_calls") or 0)
    win_cloud_calls = int(fleet.get("window_cloud_api_calls") or 0)
    if (win_local_calls + win_cloud_calls) > 0:
        local_calls_24h = win_local_calls
        cloud_calls_24h = win_cloud_calls
    else:
        local_calls_24h = int(fleet.get("local_api_calls") or 0)
        cloud_calls_24h = int(fleet.get("cloud_api_calls") or 0)
    local_tokens_24h = int(fleet.get("local_tokens") or 0)
    cloud_tokens_24h = int(fleet.get("cloud_tokens") or 0)
    local_first_profiles = fleet.get("local_first_profiles")
    local_first_count = len(local_first_profiles) if isinstance(local_first_profiles, list) else 0

    return HarnessDigest(
        harness="hermes",
        profile_count=int(fleet.get("profiles_discovered") or 0),
        sessions_24h=int(fleet.get("sessions_in_window") or 0),
        subagent_sessions_24h=int(fleet.get("subagent_sessions_in_window") or 0),
        subagent_incomplete_rate=float(fleet.get("subagent_incomplete_rate") or 0.0),
        cache_read_tokens_24h=cache_read,
        fresh_input_tokens_24h=fresh_in,
        output_tokens_24h=out_tok,
        cache_read_ratio=cache_read_ratio,
        cache_read_per_turn=cache_read_per_turn,
        api_equiv_usd_24h=float(fleet.get("cloud_cost_usd") or 0.0),
        local_call_pct=float(fleet.get("local_call_pct") or 0.0),
        local_token_pct=float(fleet.get("local_token_pct") or 0.0),
        local_fallback_rate=round(fallback_pct / 100.0, 4),
        local_api_calls_24h=local_calls_24h,
        cloud_api_calls_24h=cloud_calls_24h,
        local_tokens_24h=local_tokens_24h,
        cloud_tokens_24h=cloud_tokens_24h,
        estimated_local_usd_avoided_24h=_estimate_cloud_quota_saved_usd(local_tokens_24h),
        local_first_profile_count=local_first_count,
        monster_doc_reads_24h=int(fleet.get("monster_doc_reads") or 0),
        max_single_file_rereads_24h=int(fleet.get("max_single_file_rereads") or 0),
        largest_doc_bucket=largest_bucket,
        top_hog_class=top_hog_class,
        top_tools=sanitize_tool_names(fleet.get("top_tools") or [], limit=10),
        shield_interventions_24h=int(
            sa["window_shield_interventions"]
            if "window_shield_interventions" in sa
            else (sa.get("shield_interventions") or 0)
        ),
        tokens_saved_24h=int(
            sa["window_shield_tokens_saved"]
            if "window_shield_tokens_saved" in sa
            else (sa.get("shield_tokens_saved") or 0)
        ),
        secrets_scrubbed_24h=0,
        local_context_hogs=list(hogs),
    )


def format_summary(snapshot: dict[str, Any]) -> str:
    """Format a compact human-readable Hermes Observer scorecard."""
    f = snapshot["fleet"]
    sa = f.get("shield_attribution") or {}
    win_h = int(snapshot["window_hours"])
    lines = [
        f"Hermes Observer Snapshot ({snapshot['observed_at_iso']})",
        (
            f"  Profiles: {f['profiles_discovered']} "
            f"(local-first: {len(f['local_first_profiles'])}, cloud-first: {len(f['cloud_first_profiles'])})"
        ),
        (
            f"  Sessions: {f['sessions_total']} total ({f['sessions_in_window']} in last {win_h}h) "
            f"| Messages: {f['messages_total']} | Tool calls: {f['tool_calls_total']}"
        ),
        (
            f"  API Calls: {f['api_calls_total']} total -> Local: {f['local_api_calls']} ({f['local_call_pct']}%) "
            f"| Cloud: {f['cloud_api_calls']} (${f['cloud_cost_usd']:.4f}) "
            f"| {win_h}h Local: {f.get('window_local_call_pct', 0.0):.1f}% "
            f"| Local-First Fallback: {f.get('local_first_fallback_rate_pct', 0.0):.1f}%"
        ),
        (
            f"  Tokens: Local {f['local_tokens']:,} ({f['local_token_pct']}%) | Cloud {f['cloud_tokens']:,} "
            f"| Cache Read {f['cache_read_tokens']:,}"
        ),
        (
            f"  Snowball Ratio (cache_read/call): {f.get('cache_read_per_api_call', 0.0):,.1f} all-time "
            f"| {f.get('window_cache_read_per_api_call', 0.0):,.1f} ({win_h}h)"
        ),
        (
            f"  Hermes Shield: local_scout={sa.get('local_scout_calls', 0)} "
            f"| interventions={sa.get('shield_interventions', 0)} "
            f"| tokens_saved={sa.get('shield_tokens_saved', 0):,} "
            f"| est_quota_saved=${sa.get('estimated_cloud_quota_saved_usd', 0.0):.4f}"
        ),
    ]
    sr = sa.get("savings_range")
    if isinstance(sr, dict):
        lines.append(
            f"  Savings Range: Realistic ${float(sr.get('realistic_usd', 0.0)):.2f} "
            f"[Floor ${float(sr.get('floor_usd', 0.0)):.2f} - Ceiling ${float(sr.get('ceiling_usd', 0.0)):.2f}]"
        )
    sl = f.get("snowball_lift")
    if isinstance(sl, dict):
        win_n = int(sl.get("window_api_calls", 0))
        conf_label = "verified" if str(sl.get("confidence") or "") == "verified" else "early signal"
        delta_pct = float(sl.get("cache_read_delta_pct", 0.0))
        lines.append(
            f"  Snowball Lift vs Day 0: {delta_pct:+.1f}% "
            f"({float(sl.get('baseline_cache_read_per_call', 0.0)):,.1f} -> "
            f"{float(sl.get('current_window_cache_read_per_call', 0.0)):,.1f} cr/call) "
            f"(N={win_n}, {conf_label})"
        )
    lines.extend(
        [
            f"  Deltas emitted this sweep: {snapshot['deltas_emitted']}",
            "",
            "  Per-Profile Breakdown:",
        ]
    )
    for p in snapshot["profiles"]:
        rc = p["routing_config"]
        is_lf = bool(rc.get("primary_is_local"))
        mode = "LOCAL-FIRST" if is_lf else "CLOUD-FIRST"
        prim = f"{rc.get('primary_provider') or '?'}:{rc.get('primary_model') or '?'}"
        fb_part = f" fb={p.get('cloud_fallback_rate_pct', 0.0):4.1f}%" if is_lf else ""
        snow_part = f" cr/call={p.get('cache_read_per_api_call', 0.0):,.1f}"
        psa = p.get("shield_attribution") or {}
        shield_part = ""
        if psa.get("local_scout_calls", 0) or psa.get("shield_interventions", 0):
            shield_part = (
                f" scout={psa.get('local_scout_calls', 0)}"
                f" saved={psa.get('shield_tokens_saved', 0):,}"
            )
        lines.append(
            f"    - {p['profile']:12s} [{mode:11s} {prim}] "
            f"sess={p['sessions_total']:2d} calls={p['api_calls_total']:3d} "
            f"local={p['local_call_pct']:5.1f}%{fb_part}{snow_part} "
            f"cloud=${p['cloud_cost_usd']:.4f}{shield_part}"
        )
    if f.get("top_tools"):
        top_str = ", ".join(f"{t['tool']}({t['calls']})" for t in f["top_tools"][:8])
        lines.append(f"\n  Top Tools: {top_str}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Passive, read-only Hermes Agent Observer for Whole Body Compute."
    )
    parser.add_argument(
        "--hermes-home",
        type=Path,
        default=DEFAULT_HERMES_HOME,
        help="Path to ~/.hermes directory.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Directory for WBC observer snapshot, cursors, and delta JSONL.",
    )
    parser.add_argument(
        "--window-hours",
        type=float,
        default=24.0,
        help="Rolling activity window in hours (default: 24).",
    )
    parser.add_argument(
        "--no-persist",
        action="store_true",
        help="Print snapshot without writing snapshot/cursor/events files.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full JSON snapshot to stdout.",
    )
    parser.add_argument(
        "--watch",
        type=float,
        default=0.0,
        help="Poll interval in seconds (0 = single sweep and exit).",
    )
    args = parser.parse_args(argv)

    while True:
        snap = collect_hermes_snapshot(
            hermes_home=args.hermes_home,
            wbc_run_dir=args.run_dir,
            window_hours=args.window_hours,
            persist=not args.no_persist,
        )
        if args.json:
            print(json.dumps(snap, indent=2))
        else:
            print(format_summary(snap))
        if args.watch <= 0:
            break
        time.sleep(max(5.0, args.watch))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
