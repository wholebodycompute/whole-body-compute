"""Tier 3 Opt-In Diagnostic Support Bundle (`body support-bundle`).

Collects read-only local operational diagnostics into a scrubbed, `0o600`
Markdown + JSON bundle that users can safely inspect before sharing:

- Hardware / Apple Silicon RAM & thermal vitals (fail-open, zero mutations).
- Shield savings ledger summary (`body savings`, `skip_side_effects=True`).
- Hermes Agent snapshot (`hermes_snapshot.json`), fleet metrics, and top 10
  context hogs (if present).
- Claude Code `HarnessDigest` via `build_claude_code_digest(days=days)`,
  metadata-only top sessions (NEVER prompt/reply text), and top 10 context hogs.
- Non-secret routing headers (configured model/provider names & local-vs-cloud
  flags only - never API keys, auth headers, or tokens).

Every field passes through `scrub_bundle_data()` / `scrub_bundle_text()`:
- Reuses `whole_body_compute.redaction.redact_secrets()` + Bearer/vendor fallbacks.
- Masks `$HOME` (and any injected `home_dir`) -> `~`.
- Redacts emails (`[REDACTED_EMAIL]`) and phone numbers (`[REDACTED_PHONE]`)
  without corrupting ISO dates, version strings, IPs, or token counts.
- Optional `--anonymize-paths` replaces private directory/repo segments with
  deterministic short hashes while preserving file class/extension.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import re
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from whole_body_compute.harness_digest import classify_file_hog
from whole_body_compute.redaction import redact_secrets

BUNDLE_SCHEMA_VERSION = 1

DEFAULT_WBC_RUN_DIR = Path.home() / ".whole_body_compute" / "run"

# Upper bound on bytes read per Claude Code `.jsonl` transcript to prevent OOM.
MAX_CLAUDE_JSONL_BYTES = 8 * 1024 * 1024

DEFAULT_FEEDBACK_ENDPOINT = "https://wholebodycompute.com/api/feedback"
MAX_FEEDBACK_BUNDLE_BYTES = 96 * 1024
FEEDBACK_CATEGORIES = ("bug", "feature", "diagnostics")

_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes", "on"})
_TRUNCATION_NOTICE = "\n\n...[truncated to fit 96 KiB upload limit]\n"

# Well-known generic filenames preserved during `--anonymize-paths`.
_PRESERVED_FILENAMES = frozenset(
    {
        "claude.md",
        "agents.md",
        "readme.md",
        "pyproject.toml",
        "package.json",
        "config.yaml",
        "config.yml",
        "state.db",
    }
)

# Dict keys whose string values represent filesystem paths or project names.
_PATH_LIKE_KEYS = frozenset(
    {
        "path",
        "file_path",
        "filepath",
        "target_file",
        "project",
        "project_path",
        "cwd",
        "repo",
        "litert_cache_dir",
        "config_path",
        "snapshot_path",
        "state_db",
        "source_path",
    }
)

_BASENAME_KEYS = frozenset({"basename", "filename"})

# Allowlisted non-secret environment variables for routing diagnostics.
_NON_SECRET_ROUTING_ENV_KEYS: tuple[str, ...] = (
    "WBC_LOCAL_MODEL",
    "WBC_LOCAL_URL",
    "WBC_LOCAL_BASE_URL",
    "WBC_SCOUT_MODEL",
    "WBC_IMPLEMENT_MODEL",
    "OLLAMA_HOST",
    "OLLAMA_MODEL",
    "ANTHROPIC_MODEL",
    "OPENAI_MODEL",
    "HERMES_PROFILE",
)

# Standalone Bearer token fallback (when not preceded by `Authorization:`).
_STANDALONE_BEARER_RE = re.compile(
    r"(?i)\b(bearer\s+)(?!\[redacted\])[A-Za-z0-9._\-+/=~]{8,}"
)

# Shortened Anthropic/OpenAI fallback prefix (in case of synthetic test tokens).
_EXTRA_SECRET_RE = re.compile(r"\bsk-(?:ant|proj)-[A-Za-z0-9_\-]{10,}")

# Email address pattern.
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")

# Phone number patterns (carefully excludes ISO dates like 2026-12-07, semver
# 1.2.3, IPs 127.0.0.1, UUIDs, and raw numeric token counts).
_PHONE_RE = re.compile(
    r"(?:"
    # (555) 123-4567 or +1 (555) 123-4567
    r"(?<![A-Za-z0-9])(?:\+?1[-.\s]?)?\(\d{3}\)[-.\s]?\d{3}[-.\s]\d{4}(?![A-Za-z0-9])"
    r"|"
    # 555-123-4567, 555.123.4567, +1-555-123-4567, 1 555 123 4567
    r"(?<![A-Za-z0-9.\-])(?:\+?1[-.\s])?\d{3}[-.\s]\d{3}[-.\s]\d{4}(?![A-Za-z0-9.\-])"
    r"|"
    # International E.164 with explicit '+' and separators: +44 20 7946 0958
    r"(?<![A-Za-z0-9])\+[1-9]\d{1,2}[-.\s](?:\(\d{1,4}\)[-.\s]?)?\d{2,4}[-.\s]\d{3,4}(?:[-.\s]\d{2,4})?(?![A-Za-z0-9])"
    r")"
)

# Multi-segment filesystem path pattern for free-text anonymization.
# Excludes URLs (preceded by `://`) and ISO dates.
_TEXT_PATH_RE = re.compile(
    r"(?<!://)(?<!:)(?:(?:/|~(?=/))?[A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]+)+)"
)


def _short_hash(value: str, length: int = 6) -> str:
    """Return a deterministic short hex digest for path anonymization."""
    return hashlib.sha256(value.encode("utf-8", errors="ignore")).hexdigest()[:length]


def _normalize_home_prefixes(home_dirs: Sequence[Path | str] | None = None) -> list[str]:
    """Build a deduplicated, longest-first list of home directory prefixes to mask."""
    candidates: list[str] = []
    raw_list: list[Path | str] = [Path.home()]
    if home_dirs:
        raw_list.extend(home_dirs)

    for item in raw_list:
        if not item:
            continue
        p = Path(item)
        for variant in (str(p), str(p.expanduser())):
            v = variant.rstrip("/\\")
            if v and len(v) > 1 and v not in candidates:
                candidates.append(v)
        try:
            resolved = str(p.expanduser().resolve()).rstrip("/\\")
            if resolved and len(resolved) > 1 and resolved not in candidates:
                candidates.append(resolved)
        except OSError:
            pass

    candidates.sort(key=len, reverse=True)
    return candidates


def _mask_home_in_str(text: str, home_prefixes: Sequence[str]) -> str:
    """Replace any known `$HOME` path prefix with `~` and dash-encoded form with `-HOME`."""
    if not text or not home_prefixes:
        return text
    out = text
    for prefix in home_prefixes:
        if prefix in out:
            out = out.replace(prefix, "~")
        dash_prefix = prefix.replace("\\", "/").replace("/", "-")
        if dash_prefix and len(dash_prefix) > 1 and dash_prefix in out:
            out = out.replace(dash_prefix, "-HOME")
    return out


def anonymize_filename(name: str) -> str:
    """Anonymize a filename while preserving well-known docs and file extension."""
    clean = str(name or "").strip()
    if not clean:
        return clean
    if clean.lower() in _PRESERVED_FILENAMES:
        return clean
    if clean.startswith(".") and clean.count(".") == 1:
        return f"f_{_short_hash(clean)}"
    dot_idx = clean.rfind(".")
    if 0 < dot_idx < len(clean) - 1:
        stem = clean[:dot_idx]
        ext = clean[dot_idx:]
        if len(ext) <= 12 and re.match(r"^\.[A-Za-z0-9_]+$", ext):
            return f"f_{_short_hash(stem)}{ext.lower()}"
    return f"f_{_short_hash(clean)}"


def anonymize_path(
    raw_path: str,
    *,
    home_dirs: Sequence[Path | str] | None = None,
) -> str:
    """Replace directory/repo path segments with deterministic short hashes.

    Preserves `~` / leading `/`, well-known filenames (`CLAUDE.md`, `AGENTS.md`),
    and file extensions so diagnostics remain actionable without leaking private
    repo or client names.
    """
    if not raw_path:
        return raw_path

    prefixes = _normalize_home_prefixes(home_dirs)
    masked = _mask_home_in_str(str(raw_path), prefixes).replace("\\", "/")

    # Skip URLs
    if "://" in masked:
        return masked

    leading_slash = masked.startswith("/")
    leading_tilde = masked.startswith("~/")
    body = masked[2:] if leading_tilde else (masked[1:] if leading_slash else masked)
    if not body:
        return masked

    parts = [seg for seg in body.split("/") if seg]
    if not parts:
        return masked

    out_parts: list[str] = []
    last_idx = len(parts) - 1
    for idx, seg in enumerate(parts):
        if seg in (".", ".."):
            out_parts.append(seg)
            continue
        is_last = idx == last_idx
        if is_last and (
            seg.lower() in _PRESERVED_FILENAMES
            or ("." in seg and not seg.startswith(".") and len(seg.rsplit(".", 1)[-1]) <= 10)
        ):
            out_parts.append(anonymize_filename(seg))
        else:
            out_parts.append(f"d_{_short_hash(seg)}")

    joined = "/".join(out_parts)
    if leading_tilde:
        return f"~/{joined}"
    if leading_slash:
        return f"/{joined}"
    return joined


def scrub_bundle_text(
    text: str,
    *,
    anonymize_paths: bool = False,
    home_dirs: Sequence[Path | str] | None = None,
) -> str:
    """Scrub secrets, `$HOME`, emails, phone numbers, and (optionally) paths."""
    if not text:
        return text

    prefixes = _normalize_home_prefixes(home_dirs)

    # 1. Core repo secret redaction + standalone Bearer / short vendor prefix fallbacks.
    out = redact_secrets(text)
    out = _STANDALONE_BEARER_RE.sub(r"\1[redacted]", out)
    out = _EXTRA_SECRET_RE.sub("[redacted]", out)

    # 2. Mask $HOME -> ~.
    out = _mask_home_in_str(out, prefixes)

    # 3. Redact email addresses.
    out = _EMAIL_RE.sub("[REDACTED_EMAIL]", out)

    # 4. Redact phone numbers (preserving ISO dates, semver, IPs, numeric IDs).
    out = _PHONE_RE.sub("[REDACTED_PHONE]", out)

    # 5. Optional path anonymization in free text.
    if anonymize_paths:
        def _anon_match(m: re.Match[str]) -> str:
            tok = m.group(0)
            # Preserve common MIME types / model slugs like `claude/sonnet`? No,
            # only anonymize tokens that start with `/` or `~/` or have 2+ slashes.
            if tok.startswith(("/", "~/")) or tok.count("/") >= 2:
                return anonymize_path(tok, home_dirs=prefixes)
            return tok

        out = _TEXT_PATH_RE.sub(_anon_match, out)

    return out


def scrub_bundle_data(
    obj: Any,
    *,
    anonymize_paths: bool = False,
    home_dirs: Sequence[Path | str] | None = None,
    _key_hint: str = "",
) -> Any:
    """Recursively scrub a JSON-serializable data structure."""
    prefixes = _normalize_home_prefixes(home_dirs)

    def _walk(val: Any, key_hint: str = "") -> Any:
        if isinstance(val, dict):
            cleaned: dict[str, Any] = {}
            for k, v in val.items():
                raw_key = str(k)
                scrubbed_key = scrub_bundle_text(
                    raw_key,
                    anonymize_paths=anonymize_paths,
                    home_dirs=prefixes,
                )
                cleaned[scrubbed_key] = _walk(v, key_hint=raw_key.lower())
            return cleaned
        if isinstance(val, list):
            return [_walk(item, key_hint=key_hint) for item in val]
        if isinstance(val, tuple):
            return [_walk(item, key_hint=key_hint) for item in val]
        if isinstance(val, str):
            s = scrub_bundle_text(
                val,
                anonymize_paths=False,
                home_dirs=prefixes,
            )
            if anonymize_paths:
                if key_hint in _PATH_LIKE_KEYS:
                    s = anonymize_path(s, home_dirs=prefixes)
                elif key_hint in _BASENAME_KEYS:
                    s = anonymize_filename(s)
                else:
                    s = scrub_bundle_text(
                        s,
                        anonymize_paths=True,
                        home_dirs=prefixes,
                    )
            return s
        return val

    return _walk(obj, key_hint=_key_hint.lower())


def _collect_hardware_vitals(
    vitals_fn: Callable[[], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Collect read-only hardware/RAM vitals without slow subprocesses or mutations."""
    if vitals_fn is not None:
        try:
            raw = vitals_fn()
            if isinstance(raw, dict):
                return dict(raw)
        except Exception:  # noqa: BLE001, S110
            pass

    vitals: dict[str, Any] = {
        "os": platform.system(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count() or 0,
        "thermal_state": "UNKNOWN",
        "free_ram_gb": None,
        "total_ram_gb": None,
        "swap_used_gb": None,
        "available": False,
    }
    if platform.system() == "Darwin":
        mac_ver = platform.mac_ver()[0]
        if mac_ver:
            vitals["macos_version"] = mac_ver

    try:
        from whole_body_compute.thermal import ThermalSupervisor

        tel = ThermalSupervisor().get_telemetry()
        vitals["free_ram_gb"] = round(float(getattr(tel, "free_ram_gb", 0.0) or 0.0), 2)
        vitals["total_ram_gb"] = round(float(getattr(tel, "total_ram_gb", 0.0) or 0.0), 2)
        vitals["swap_used_gb"] = round(float(getattr(tel, "swap_used_gb", 0.0) or 0.0), 2)
        vitals["thermal_state"] = str(getattr(tel, "thermal_state", "UNKNOWN") or "UNKNOWN")
        vitals["available"] = True
        return vitals
    except Exception:  # noqa: BLE001, S110
        pass

    try:
        import psutil

        vm = psutil.virtual_memory()
        sm = psutil.swap_memory()
        vitals["total_ram_gb"] = round(vm.total / (1024**3), 2)
        vitals["free_ram_gb"] = round(vm.available / (1024**3), 2)
        vitals["swap_used_gb"] = round(sm.used / (1024**3), 2)
        vitals["available"] = True
    except Exception:  # noqa: BLE001, S110
        pass

    return vitals


def _collect_shield_savings(
    *,
    days: int,
    savings_db_path: Path | None,
    isolated: bool,
) -> dict[str, Any]:
    """Read Shield savings ledger summary (`skip_side_effects=True`, fail-open)."""
    if isolated and (
        savings_db_path is None or savings_db_path.is_symlink() or not savings_db_path.is_file()
    ):
        return {"available": False, "reason": "no_savings_ledger"}

    if savings_db_path is not None and (savings_db_path.is_symlink() or not savings_db_path.is_file()):
        return {"available": False, "reason": "no_savings_ledger"}

    window_str = "24h" if days <= 1 else ("7d" if days <= 7 else "30d")
    try:
        from whole_body_compute.shield import get_savings_summary

        summary = get_savings_summary(
            db_path=savings_db_path,
            window=window_str,
            top_limit=10,
            skip_side_effects=True,
        )
        if not isinstance(summary, dict):
            return {"available": False, "reason": "invalid_summary"}
        return {
            "available": True,
            "window": window_str,
            "total_events": int(summary.get("total_events") or 0),
            "direct_tokens_saved": int(summary.get("direct_tokens_saved") or 0),
            "cumulative_tokens_saved": int(
                summary.get("cumulative_tokens_saved")
                or summary.get("direct_tokens_saved")
                or 0
            ),
            "estimated_usd_saved": round(float(summary.get("estimated_usd_saved") or 0.0), 4),
            "time_saved_sec": round(float(summary.get("time_saved_sec") or 0.0), 2),
            "secrets_scrubbed": int(
                summary.get("secrets_scrubbed") or summary.get("secrets_blocked") or 0
            ),
            "active_model": str(summary.get("active_model") or ""),
        }
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "reason": f"unavailable ({type(exc).__name__})"}


def _collect_hermes_snapshot(snapshot_path: Path | None) -> dict[str, Any]:
    """Read `hermes_snapshot.json` if present, extracting fleet metrics & top 10 hogs."""
    if snapshot_path is None or snapshot_path.is_symlink() or not snapshot_path.is_file():
        return {"available": False, "fleet": {}, "top_context_hogs": [], "profiles": []}

    try:
        raw = json.loads(snapshot_path.read_text(encoding="utf-8", errors="ignore"))
    except (OSError, ValueError):
        return {"available": False, "fleet": {}, "top_context_hogs": [], "profiles": []}

    if not isinstance(raw, dict):
        return {"available": False, "fleet": {}, "top_context_hogs": [], "profiles": []}

    fleet = raw.get("fleet") if isinstance(raw.get("fleet"), dict) else {}
    profiles_raw = raw.get("profiles") if isinstance(raw.get("profiles"), list) else []

    # Collect top_context_hogs from fleet or aggregate across profiles (top 10).
    hogs: list[dict[str, Any]] = []
    if isinstance(fleet.get("top_context_hogs"), list):
        hogs = [h for h in fleet["top_context_hogs"] if isinstance(h, dict)]
    elif isinstance(raw.get("top_context_hogs"), list):
        hogs = [h for h in raw["top_context_hogs"] if isinstance(h, dict)]
    else:
        for prof in profiles_raw:
            if isinstance(prof, dict) and isinstance(prof.get("top_context_hogs"), list):
                for h in prof["top_context_hogs"]:
                    if isinstance(h, dict):
                        hogs.append(h)

    hogs.sort(
        key=lambda h: (
            int(h.get("reads") or 0) * max(int(h.get("size_bytes") or 0), 1),
            int(h.get("reads") or 0),
        ),
        reverse=True,
    )

    clean_profiles: list[dict[str, Any]] = []
    for prof in profiles_raw:
        if not isinstance(prof, dict):
            continue
        clean_profiles.append(
            {
                "name": str(prof.get("name") or "unknown"),
                "sessions_window": int(
                    prof.get("sessions_window") or prof.get("sessions_24h") or 0
                ),
                "local_call_pct": round(float(prof.get("local_call_pct") or 0.0), 1),
                "local_token_pct": round(float(prof.get("local_token_pct") or 0.0), 1),
                "routing": prof.get("routing") if isinstance(prof.get("routing"), dict) else {},
            }
        )

    fleet_clean = {k: v for k, v in fleet.items() if k != "top_context_hogs"}
    return {
        "available": True,
        "observed_at_iso": str(raw.get("observed_at_iso") or ""),
        "window_hours": raw.get("window_hours"),
        "fleet": fleet_clean,
        "top_context_hogs": hogs[:10],
        "profiles": clean_profiles,
    }


def _collect_claude_top_sessions(
    claude_dir: Path | None,
    *,
    days: int,
    limit: int = 10,
    now_ts: float | None = None,
) -> list[dict[str, Any]]:
    """Scan Claude Code JSONL transcripts for METADATA-ONLY top sessions.

    Strictly never reads, stores, or returns prompt or assistant reply text.
    """
    if claude_dir is None or claude_dir.is_symlink() or not claude_dir.is_dir():
        return []

    eff_now = float(now_ts) if now_ts is not None else time.time()
    cutoff = eff_now - (max(1, int(days)) * 86400.0)
    mtime_floor = cutoff - 3600.0
    root_str = str(claude_dir)
    sessions: list[dict[str, Any]] = []

    for dirpath, dirnames, filenames in os.walk(root_str, followlinks=False):
        dirnames[:] = [d for d in dirnames if not os.path.islink(os.path.join(dirpath, d))]
        for fn in filenames:
            if not fn.endswith(".jsonl"):
                continue
            full_p = os.path.join(dirpath, fn)
            try:
                st = os.lstat(full_p)
            except OSError:
                continue
            if os.path.islink(full_p) or st.st_mtime < mtime_floor:
                continue

            rel_s = full_p[len(root_str) :].lstrip("/\\").replace("\\", "/")
            project_seg = rel_s.rsplit("/", 1)[0] if "/" in rel_s else ""
            is_subagent = ("/subagents/" in rel_s.lower()) or fn.lower().startswith("agent-")

            turns = 0
            cache_read = 0
            fresh_in = 0
            out_tok = 0
            model_name = ""
            last_ts = st.st_mtime
            seen_dedup: set[tuple[str, str]] = set()

            bytes_read = 0
            try:
                with open(full_p, "rb") as fh:
                    idx = 0
                    while bytes_read < MAX_CLAUDE_JSONL_BYTES:
                        remaining = MAX_CLAUDE_JSONL_BYTES - bytes_read
                        raw_line = fh.readline(remaining + 1)
                        if not raw_line:
                            break
                        bytes_read += len(raw_line)
                        if bytes_read > MAX_CLAUDE_JSONL_BYTES:
                            break
                        idx += 1
                        s = raw_line.decode("utf-8", errors="ignore").strip()
                        if not s or not s.startswith("{"):
                            continue
                        try:
                            obj = json.loads(s)
                        except ValueError:
                            continue
                        if not isinstance(obj, dict):
                            continue
                        if obj.get("isSidechain") is True:
                            is_subagent = True

                        msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
                        raw_model = str(msg.get("model") or obj.get("model") or "")
                        if raw_model and raw_model != "<synthetic>":
                            model_name = raw_model

                        usage = (
                            msg.get("usage")
                            if isinstance(msg.get("usage"), dict)
                            else (obj.get("usage") if isinstance(obj.get("usage"), dict) else None)
                        )
                        if isinstance(usage, dict) and (
                            "input_tokens" in usage
                            or "cache_read_input_tokens" in usage
                            or "output_tokens" in usage
                        ):
                            mid = str(msg.get("id") or obj.get("messageId") or "").strip()
                            rid = str(obj.get("requestId") or msg.get("requestId") or "").strip()
                            key = (mid, rid) if (mid or rid) else (f"_line_{idx}", "")
                            if key in seen_dedup:
                                continue
                            seen_dedup.add(key)
                            turns += 1
                            fresh_in += max(0, int(usage.get("input_tokens") or 0))
                            cache_read += max(0, int(usage.get("cache_read_input_tokens") or 0))
                            out_tok += max(0, int(usage.get("output_tokens") or 0))
            except OSError:
                continue

            if turns == 0 and (fresh_in + cache_read + out_tok) == 0:
                continue

            sessions.append(
                {
                    "session_id": _short_hash(fn[:-6], length=10),
                    "project": project_seg or "root",
                    "model": model_name or "unknown",
                    "is_subagent": is_subagent,
                    "turns": turns,
                    "cache_read_tokens": cache_read,
                    "fresh_input_tokens": fresh_in,
                    "output_tokens": out_tok,
                    "total_tokens": cache_read + fresh_in + out_tok,
                    "last_activity_iso": _dt.datetime.fromtimestamp(
                        last_ts, tz=_dt.timezone.utc
                    ).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
            )

    sessions.sort(key=lambda s: (s["total_tokens"], s["turns"]), reverse=True)
    return sessions[:limit]


def _collect_claude_code_section(
    *,
    days: int,
    claude_dir: Path | None,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Collect Claude Code `HarnessDigest`, metadata-only top sessions, and top 10 hogs."""
    if claude_dir is None or claude_dir.is_symlink() or not claude_dir.is_dir():
        return {
            "available": False,
            "digest": {},
            "top_sessions": [],
            "top_context_hogs": [],
        }

    try:
        from whole_body_compute.subscription_audit import build_claude_code_digest

        digest = build_claude_code_digest(
            days=days,
            claude_dir=claude_dir,
            now_ts=now_ts,
        )
        props = digest.to_posthog_properties()
        hogs = list(getattr(digest, "local_context_hogs", []) or [])[:10]
        top_sessions = _collect_claude_top_sessions(
            claude_dir,
            days=days,
            limit=10,
            now_ts=now_ts,
        )
        return {
            "available": True,
            "digest": props,
            "top_sessions": top_sessions,
            "top_context_hogs": hogs,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "available": False,
            "error": type(exc).__name__,
            "digest": {},
            "top_sessions": [],
            "top_context_hogs": [],
        }


def _collect_non_secret_routing_headers(
    *,
    hermes_home: Path | None,
    hermes_snapshot: dict[str, Any],
) -> dict[str, Any]:
    """Collect non-secret model/provider routing headers (never API keys/tokens)."""
    env_routing: dict[str, str] = {}
    for k in _NON_SECRET_ROUTING_ENV_KEYS:
        val = os.environ.get(k, "").strip()
        if val:
            env_routing[k] = val

    hermes_profiles_routing: dict[str, dict[str, Any]] = {}

    # 1. From snapshot profiles (if already parsed by observer)
    for prof in hermes_snapshot.get("profiles", []):
        if not isinstance(prof, dict):
            continue
        pname = str(prof.get("name") or "").strip()
        rt = prof.get("routing")
        if pname and isinstance(rt, dict) and rt:
            hermes_profiles_routing[pname] = {
                "primary_provider": rt.get("primary_provider"),
                "primary_model": rt.get("primary_model"),
                "primary_base_url": rt.get("primary_base_url"),
                "primary_is_local": bool(rt.get("primary_is_local", False)),
                "fallback_count": len(rt.get("fallback_providers") or []),
            }

    # 2. Directly from ~/.hermes/config.yaml & profiles/*/config.yaml (read-only)
    if hermes_home is not None and not hermes_home.is_symlink() and hermes_home.is_dir():
        try:
            from whole_body_compute.integrations.hermes_observer import (
                parse_profile_routing_config,
            )

            candidates: list[tuple[str, Path]] = [("default", hermes_home / "config.yaml")]
            pdir = hermes_home / "profiles"
            if pdir.is_dir() and not pdir.is_symlink():
                for child in sorted(pdir.iterdir()):
                    if child.is_dir() and not child.is_symlink():
                        candidates.append((child.name, child / "config.yaml"))

            for pname, cfg_path in candidates:
                if cfg_path.is_symlink() or not cfg_path.is_file() or pname in hermes_profiles_routing:
                    continue
                rt = parse_profile_routing_config(cfg_path)
                hermes_profiles_routing[pname] = {
                    "primary_provider": rt.get("primary_provider"),
                    "primary_model": rt.get("primary_model"),
                    "primary_base_url": rt.get("primary_base_url"),
                    "primary_is_local": bool(rt.get("primary_is_local", False)),
                    "fallback_count": len(rt.get("fallback_providers") or []),
                }
        except Exception:  # noqa: BLE001, S110
            pass

    return {
        "env_routing": env_routing,
        "hermes_profiles": hermes_profiles_routing,
    }


def collect_support_bundle(
    *,
    days: int = 1,
    anonymize_paths: bool = False,
    run_dir: Path | str | None = None,
    home_dir: Path | str | None = None,
    claude_dir: Path | str | None = None,
    hermes_snapshot_path: Path | str | None = None,
    hermes_home: Path | str | None = None,
    savings_db_path: Path | str | None = None,
    vitals_fn: Callable[[], dict[str, Any]] | None = None,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Collect and scrub a complete Tier 3 opt-in diagnostic support bundle.

    All paths are injectable so unit tests run completely isolated in `tmp_path`
    without reading the developer's real home directory.
    """
    eff_days = max(1, int(days))
    eff_now = float(now_ts) if now_ts is not None else time.time()
    generated_iso = _dt.datetime.fromtimestamp(eff_now, tz=_dt.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )

    isolated = any(
        p is not None
        for p in (run_dir, home_dir, claude_dir, hermes_snapshot_path, hermes_home, savings_db_path)
    )

    resolved_home = Path(home_dir).expanduser() if home_dir is not None else Path.home()
    resolved_run_dir = (
        Path(run_dir).expanduser()
        if run_dir is not None
        else (resolved_home / ".whole_body_compute" / "run")
    )
    resolved_snapshot = (
        Path(hermes_snapshot_path).expanduser()
        if hermes_snapshot_path is not None
        else (resolved_run_dir / "hermes_snapshot.json")
    )
    resolved_claude_dir = (
        Path(claude_dir).expanduser()
        if claude_dir is not None
        else (resolved_home / ".claude" / "projects")
    )
    resolved_hermes_home = (
        Path(hermes_home).expanduser()
        if hermes_home is not None
        else (resolved_home / ".hermes")
    )
    resolved_savings_db: Path | None = (
        Path(savings_db_path).expanduser()
        if savings_db_path is not None
        else (
            resolved_home / ".whole_body_compute" / "shield_telemetry.db"
            if isolated
            else None
        )
    )

    home_dirs_for_mask: list[Path | str] = [resolved_home]
    if home_dir is not None:
        home_dirs_for_mask.append(Path.home())

    vitals = _collect_hardware_vitals(vitals_fn=vitals_fn)
    savings = _collect_shield_savings(
        days=eff_days,
        savings_db_path=resolved_savings_db,
        isolated=isolated,
    )
    hermes = _collect_hermes_snapshot(resolved_snapshot)
    claude_code = _collect_claude_code_section(
        days=eff_days,
        claude_dir=resolved_claude_dir,
        now_ts=eff_now,
    )
    routing = _collect_non_secret_routing_headers(
        hermes_home=resolved_hermes_home,
        hermes_snapshot=hermes,
    )
    try:
        from whole_body_compute.hygiene_audit import collect_hygiene_audit

        combined_hogs = list(claude_code.get("top_context_hogs") or []) + list(
            hermes.get("top_context_hogs") or []
        )
        hygiene = collect_hygiene_audit(
            days=eff_days,
            repo_dir=None if isolated else Path.cwd(),
            home_dir=resolved_home,
            claude_projects_dir=resolved_claude_dir,
            hermes_home=resolved_hermes_home,
            anonymize_paths=anonymize_paths,
            precomputed_hogs=combined_hogs,
        )
    except (OSError, ValueError, ImportError, RuntimeError):
        hygiene = {}

    # Ensure every context hog carries anonymous file_class / size_bucket
    for section in (hermes, claude_code):
        for hog in section.get("top_context_hogs", []):
            if isinstance(hog, dict) and ("file_class" not in hog or "size_bucket" not in hog):
                fclass, sbucket = classify_file_hog(
                    str(hog.get("path") or hog.get("basename") or ""),
                    int(hog.get("size_bytes") or 0),
                )
                hog.setdefault("file_class", fclass)
                hog.setdefault("size_bucket", sbucket)

    raw_bundle: dict[str, Any] = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "generated_at_iso": generated_iso,
        "window_days": eff_days,
        "privacy": {
            "secrets_scrubbed": True,
            "emails_scrubbed": True,
            "phones_scrubbed": True,
            "home_masked": True,
            "paths_anonymized": bool(anonymize_paths),
            "metadata_only": True,
        },
        "hardware_vitals": vitals,
        "shield_savings": savings,
        "hermes": hermes,
        "claude_code": claude_code,
        "routing_headers": routing,
        "hygiene_audit": hygiene,
    }

    return scrub_bundle_data(
        raw_bundle,
        anonymize_paths=anonymize_paths,
        home_dirs=home_dirs_for_mask,
    )


def format_support_bundle_markdown(
    bundle: dict[str, Any],
    *,
    anonymize_paths: bool = False,
    home_dirs: Sequence[Path | str] | None = None,
) -> str:
    """Render a scrubbed support bundle dictionary into readable Markdown."""
    lines: list[str] = [
        "# Whole Body Compute - Opt-In Diagnostic Support Bundle",
        "",
        f"- **Generated (UTC):** `{bundle.get('generated_at_iso', '')}`",
        f"- **Window:** `{bundle.get('window_days', 1)} day(s)`",
        f"- **Schema Version:** `{bundle.get('schema_version', BUNDLE_SCHEMA_VERSION)}`",
    ]
    priv = bundle.get("privacy") if isinstance(bundle.get("privacy"), dict) else {}
    lines.extend(
        [
            (
                f"- **Privacy Scrubbing:** secrets=`{priv.get('secrets_scrubbed', True)}`, "
                f"emails=`{priv.get('emails_scrubbed', True)}`, "
                f"phones=`{priv.get('phones_scrubbed', True)}`, "
                f"home_masked=`{priv.get('home_masked', True)}`, "
                f"paths_anonymized=`{priv.get('paths_anonymized', anonymize_paths)}`, "
                f"metadata_only=`{priv.get('metadata_only', True)}`"
            ),
            "",
            "## 1. Hardware & RAM Vitals",
            "",
        ]
    )

    vitals = bundle.get("hardware_vitals") if isinstance(bundle.get("hardware_vitals"), dict) else {}
    lines.append(f"- **OS / Arch:** `{vitals.get('os', 'unknown')}` / `{vitals.get('machine', 'unknown')}`")
    if vitals.get("macos_version"):
        lines.append(f"- **macOS:** `{vitals['macos_version']}`")
    lines.append(f"- **Python:** `{vitals.get('python_version', 'unknown')}` | **CPUs:** `{vitals.get('cpu_count', 0)}`")
    lines.append(
        f"- **RAM:** free `{vitals.get('free_ram_gb')}` GB / total `{vitals.get('total_ram_gb')}` GB "
        f"| **Swap:** `{vitals.get('swap_used_gb')}` GB | **Thermal:** `{vitals.get('thermal_state', 'UNKNOWN')}`"
    )

    lines.extend(["", "## 2. Shield Savings Ledger", ""])
    sav = bundle.get("shield_savings") if isinstance(bundle.get("shield_savings"), dict) else {}
    if sav.get("available"):
        lines.extend(
            [
                f"- **Window:** `{sav.get('window', '24h')}` | **Events:** `{sav.get('total_events', 0)}`",
                (
                    f"- **Tokens Saved:** `{sav.get('cumulative_tokens_saved', 0):,}` "
                    f"(direct `{sav.get('direct_tokens_saved', 0):,}`)"
                ),
                (
                    f"- **Est. Cloud USD Saved:** `${float(sav.get('estimated_usd_saved', 0.0)):.4f}` "
                    f"| **Secrets Scrubbed:** `{sav.get('secrets_scrubbed', 0)}`"
                ),
            ]
        )
    else:
        lines.append(f"- _Not available ({sav.get('reason', 'not_found')})_")

    lines.extend(["", "## 3. Hermes Fleet Snapshot", ""])
    hermes = bundle.get("hermes") if isinstance(bundle.get("hermes"), dict) else {}
    if hermes.get("available"):
        fleet = hermes.get("fleet") if isinstance(hermes.get("fleet"), dict) else {}
        lines.append(
            f"- **Observed (UTC):** `{hermes.get('observed_at_iso', '')}` "
            f"| **Profiles:** `{len(hermes.get('profiles', []))}`"
        )
        if fleet:
            for k in sorted(fleet.keys()):
                v = fleet[k]
                if not isinstance(v, (dict, list)):
                    lines.append(f"- **{k}:** `{v}`")
        h_hogs = hermes.get("top_context_hogs") if isinstance(hermes.get("top_context_hogs"), list) else []
        if h_hogs:
            lines.extend(["", "### Hermes Top Context Hogs (Top 10)", ""])
            lines.append("| Path / File | Class | Size Bucket | Reads |")
            lines.append("|---|---|---|---|")
            for h in h_hogs[:10]:
                if not isinstance(h, dict):
                    continue
                label = str(h.get("path") or h.get("basename") or "unknown")
                lines.append(
                    f"| `{label}` | `{h.get('file_class', 'other')}` | "
                    f"`{h.get('size_bucket', 'none')}` | `{h.get('reads', 0)}` |"
                )
    else:
        lines.append("- _No `hermes_snapshot.json` found._")

    lines.extend(["", "## 4. Claude Code Harness Digest (Metadata Only)", ""])
    cc = bundle.get("claude_code") if isinstance(bundle.get("claude_code"), dict) else {}
    if cc.get("available"):
        dig = cc.get("digest") if isinstance(cc.get("digest"), dict) else {}
        lines.extend(
            [
                (
                    f"- **Sessions:** `{dig.get('sessions_24h', 0)}` "
                    f"(subagents: `{dig.get('subagent_sessions_24h', 0)}`, "
                    f"incomplete rate: `{dig.get('subagent_incomplete_rate', 0.0)}`)"
                ),
                (
                    f"- **Tokens:** cache_read=`{dig.get('cache_read_tokens_24h', 0):,}`, "
                    f"fresh_in=`{dig.get('fresh_input_tokens_24h', 0):,}`, "
                    f"output=`{dig.get('output_tokens_24h', 0):,}`"
                ),
                (
                    f"- **Cache Read Ratio:** `{dig.get('cache_read_ratio', 0.0)}` "
                    f"| **Per Turn:** `{dig.get('cache_read_per_turn', 0.0)}` "
                    f"| **API Equiv USD:** `${float(dig.get('api_equiv_usd_24h', 0.0)):.4f}`"
                ),
                (
                    f"- **Monster Doc Reads:** `{dig.get('monster_doc_reads_24h', 0)}` "
                    f"| **Largest Bucket:** `{dig.get('largest_doc_bucket', 'none')}` "
                    f"| **Top Hog Class:** `{dig.get('top_hog_class', 'none')}`"
                ),
            ]
        )
        sessions = cc.get("top_sessions") if isinstance(cc.get("top_sessions"), list) else []
        if sessions:
            lines.extend(["", "### Claude Code Top Sessions (Metadata Only)", ""])
            lines.append("| Session | Project | Model | Turns | Total Tokens | Subagent |")
            lines.append("|---|---|---|---|---|---|")
            for s in sessions[:10]:
                if not isinstance(s, dict):
                    continue
                lines.append(
                    f"| `{s.get('session_id', '')}` | `{s.get('project', '')}` | "
                    f"`{s.get('model', '')}` | `{s.get('turns', 0)}` | "
                    f"`{s.get('total_tokens', 0):,}` | `{s.get('is_subagent', False)}` |"
                )
        c_hogs = cc.get("top_context_hogs") if isinstance(cc.get("top_context_hogs"), list) else []
        if c_hogs:
            lines.extend(["", "### Claude Code Top Context Hogs (Top 10)", ""])
            lines.append("| Path / File | Class | Size Bucket | Reads |")
            lines.append("|---|---|---|---|")
            for h in c_hogs[:10]:
                if not isinstance(h, dict):
                    continue
                label = str(h.get("path") or h.get("basename") or "unknown")
                lines.append(
                    f"| `{label}` | `{h.get('file_class', 'other')}` | "
                    f"`{h.get('size_bucket', 'none')}` | `{h.get('reads', 0)}` |"
                )
    else:
        lines.append("- _No Claude Code transcripts found in window._")

    lines.extend(["", "## 5. Non-Secret Routing Headers", ""])
    rt = bundle.get("routing_headers") if isinstance(bundle.get("routing_headers"), dict) else {}
    env_rt = rt.get("env_routing") if isinstance(rt.get("env_routing"), dict) else {}
    hp_rt = rt.get("hermes_profiles") if isinstance(rt.get("hermes_profiles"), dict) else {}
    if env_rt:
        lines.append("### Environment Routing")
        for k, v in sorted(env_rt.items()):
            lines.append(f"- `{k}`: `{v}`")
    if hp_rt:
        lines.append("### Hermes Profile Routing")
        for pname, cfg in sorted(hp_rt.items()):
            if not isinstance(cfg, dict):
                continue
            lines.append(
                f"- **{pname}:** provider=`{cfg.get('primary_provider')}`, "
                f"model=`{cfg.get('primary_model')}`, "
                f"local=`{cfg.get('primary_is_local', False)}`, "
                f"fallbacks=`{cfg.get('fallback_count', 0)}`"
            )
    if not env_rt and not hp_rt:
        lines.append("- _No custom routing headers detected._")

    hyg = bundle.get("hygiene_audit") if isinstance(bundle.get("hygiene_audit"), dict) else {}
    if hyg:
        from whole_body_compute.hygiene_audit import format_hygiene_markdown_lines

        lines.extend(["", "## 6. Local Hygiene Audit", ""])
        lines.extend(format_hygiene_markdown_lines(hyg))

    lines.append("")
    raw_md = "\n".join(lines)
    return scrub_bundle_text(
        raw_md,
        anonymize_paths=anonymize_paths,
        home_dirs=home_dirs,
    )


def _atomic_write_text_0600(path: Path, content: str) -> None:
    """Atomically write UTF-8 text to `path` with strict `0o600` permissions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".support-bundle-", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        os.chmod(tmp_path, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, path)
        os.chmod(path, 0o600)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _resolve_output_paths(
    out_path: Path | str | None,
    run_dir: Path,
    now_ts: float,
) -> tuple[Path, Path]:
    """Resolve `(markdown_path, json_path)` for the support bundle."""
    if out_path is None:
        slug = _dt.datetime.fromtimestamp(now_ts, tz=_dt.timezone.utc).strftime("%Y%m%d-%H%M")
        return (
            run_dir / f"support-bundle-{slug}.md",
            run_dir / f"support-bundle-{slug}.json",
        )

    target = Path(out_path).expanduser()
    suffix = target.suffix.lower()
    if suffix == ".json":
        return target.with_suffix(".md"), target
    if suffix in (".md", ".markdown"):
        return target, target.with_suffix(".json")
    if suffix == "":
        return target.with_suffix(".md"), target.with_suffix(".json")
    return target, target.with_suffix(".json")


def write_support_bundle(
    *,
    out_path: Path | str | None = None,
    days: int = 1,
    anonymize_paths: bool = False,
    run_dir: Path | str | None = None,
    home_dir: Path | str | None = None,
    claude_dir: Path | str | None = None,
    hermes_snapshot_path: Path | str | None = None,
    hermes_home: Path | str | None = None,
    savings_db_path: Path | str | None = None,
    vitals_fn: Callable[[], dict[str, Any]] | None = None,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Collect, scrub, and atomically write both `.md` and `.json` (`0o600`) bundles."""
    eff_now = float(now_ts) if now_ts is not None else time.time()
    resolved_home = Path(home_dir).expanduser() if home_dir is not None else Path.home()
    resolved_run_dir = (
        Path(run_dir).expanduser()
        if run_dir is not None
        else (resolved_home / ".whole_body_compute" / "run")
    )

    bundle = collect_support_bundle(
        days=days,
        anonymize_paths=anonymize_paths,
        run_dir=run_dir,
        home_dir=home_dir,
        claude_dir=claude_dir,
        hermes_snapshot_path=hermes_snapshot_path,
        hermes_home=hermes_home,
        savings_db_path=savings_db_path,
        vitals_fn=vitals_fn,
        now_ts=eff_now,
    )

    home_dirs_for_mask: list[Path | str] = [resolved_home]
    if home_dir is not None:
        home_dirs_for_mask.append(Path.home())

    md_text = format_support_bundle_markdown(
        bundle,
        anonymize_paths=anonymize_paths,
        home_dirs=home_dirs_for_mask,
    )
    json_text = json.dumps(bundle, indent=2, sort_keys=True) + "\n"

    md_path, json_path = _resolve_output_paths(out_path, resolved_run_dir, eff_now)
    _atomic_write_text_0600(md_path, md_text)
    _atomic_write_text_0600(json_path, json_text)

    return {
        "ok": True,
        "markdown_path": str(md_path),
        "json_path": str(json_path),
        "window_days": max(1, int(days)),
        "anonymize_paths": bool(anonymize_paths),
        "permissions": "0600",
        "bundle": bundle,
    }


def is_airgap_active() -> bool:
    """Return True when `WBC_OFFLINE` or `WBC_AIRGAP` is set to a truthy value."""
    for env_var in ("WBC_OFFLINE", "WBC_AIRGAP"):
        if os.environ.get(env_var, "").strip().lower() in _TRUTHY_ENV_VALUES:
            return True
    return False


def _truncate_utf8_markdown(text: str, max_bytes: int = MAX_FEEDBACK_BUNDLE_BYTES) -> str:
    """Truncate UTF-8 markdown cleanly on a character boundary within `max_bytes`."""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    notice_bytes = _TRUNCATION_NOTICE.encode("utf-8")
    budget = max(0, max_bytes - len(notice_bytes))
    prefix = raw[:budget].decode("utf-8", errors="ignore")
    return prefix + _TRUNCATION_NOTICE


def _build_bundle_summary(
    bundle: dict[str, Any],
    *,
    days: int,
    anonymize_paths: bool,
    home_dirs: Sequence[Path | str] | None = None,
) -> dict[str, Any]:
    """Build a compact, scrubbed metadata summary from a collected support bundle."""
    vitals = bundle.get("hardware_vitals") if isinstance(bundle.get("hardware_vitals"), dict) else {}
    hardware: dict[str, Any] = {
        k: vitals[k]
        for k in (
            "os",
            "machine",
            "macos_version",
            "python_version",
            "cpu_count",
            "free_ram_gb",
            "total_ram_gb",
            "swap_used_gb",
            "thermal_state",
        )
        if k in vitals
    }
    summary: dict[str, Any] = {
        "generated_at": str(bundle.get("generated_at_iso") or ""),
        "days": int(bundle.get("window_days") or max(1, int(days))),
        "schema_version": int(bundle.get("schema_version") or BUNDLE_SCHEMA_VERSION),
        "hardware": hardware,
    }
    sav = bundle.get("shield_savings") if isinstance(bundle.get("shield_savings"), dict) else {}
    if sav.get("available") and "estimated_usd_saved" in sav:
        summary["savings_usd"] = sav["estimated_usd_saved"]
    return scrub_bundle_data(
        summary,
        anonymize_paths=anonymize_paths,
        home_dirs=home_dirs,
    )


def submit_support_feedback(
    *,
    category: str = "bug",
    title: str = "",
    description: str = "",
    contact_email: str = "",
    include_bundle: bool = True,
    anonymize_paths: bool = True,
    days: int = 7,
    endpoint: str | None = None,
    timeout_sec: float = 10.0,
    **collect_kwargs: Any,
) -> dict[str, Any]:
    """Submit opt-in feedback and/or a scrubbed diagnostic support bundle."""
    norm_category = str(category or "bug").strip().lower()
    if norm_category not in FEEDBACK_CATEGORIES:
        return {"ok": False, "error": f"Invalid category: {norm_category}"}

    if norm_category == "diagnostics":
        include_bundle = True

    clean_title = str(title or "").strip()
    clean_description = str(description or "").strip()
    clean_email = str(contact_email or "").strip()

    if norm_category in ("bug", "feature") and not clean_title and not clean_description:
        return {"ok": False, "error": "Please provide a title or description."}

    if is_airgap_active():
        return {
            "ok": False,
            "airgap_active": True,
            "error": (
                "Air-gap mode active (WBC_OFFLINE / WBC_AIRGAP); upload blocked. "
                "Run `body support-bundle` to save locally."
            ),
        }

    bundle_markdown = ""
    bundle_summary: dict[str, Any] = {}
    if include_bundle:
        home_dir_kw = collect_kwargs.get("home_dir")
        home_dirs_for_mask: list[Path | str] | None = None
        if home_dir_kw is not None:
            home_dirs_for_mask = [Path(home_dir_kw).expanduser(), Path.home()]

        bundle = collect_support_bundle(
            days=days,
            anonymize_paths=anonymize_paths,
            **collect_kwargs,
        )
        raw_md = format_support_bundle_markdown(
            bundle,
            anonymize_paths=anonymize_paths,
            home_dirs=home_dirs_for_mask,
        )
        bundle_markdown = _truncate_utf8_markdown(raw_md, MAX_FEEDBACK_BUNDLE_BYTES)
        bundle_summary = _build_bundle_summary(
            bundle,
            days=days,
            anonymize_paths=anonymize_paths,
            home_dirs=home_dirs_for_mask,
        )

    target_url = str(
        endpoint or os.environ.get("WBC_FEEDBACK_URL") or DEFAULT_FEEDBACK_ENDPOINT
    ).strip()
    if not target_url.startswith(("https://", "http://")):
        return {"ok": False, "error": f"Invalid feedback endpoint URL: {target_url}"}

    try:
        from whole_body_compute import __version__ as app_version
    except Exception:  # noqa: BLE001
        app_version = "0.0.0"

    payload: dict[str, Any] = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "category": norm_category,
        "title": clean_title,
        "description": clean_description,
        "contact_email": clean_email,
        "include_bundle": bool(include_bundle),
        "anonymize_paths": bool(anonymize_paths),
        "app_version": app_version,
        "platform": f"{platform.system()}-{platform.machine()}",
        "bundle_markdown": bundle_markdown,
        "bundle_summary": bundle_summary,
    }

    req = urllib.request.Request(
        target_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": f"whole-body-compute/{app_version}",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=float(timeout_sec)) as resp:
            raw_resp = resp.read().decode("utf-8", errors="replace")
            status_code = int(getattr(resp, "status", 200) or 200)
    except urllib.error.HTTPError as exc:
        err_msg = f"HTTP {exc.code}: {exc.reason}"
        try:
            err_body = exc.read().decode("utf-8", errors="replace").strip()
            if err_body:
                parsed_err = json.loads(err_body)
                if isinstance(parsed_err, dict) and parsed_err.get("error"):
                    err_msg = str(parsed_err["error"])
        except (OSError, json.JSONDecodeError):
            pass
        return {"ok": False, "status_code": exc.code, "error": err_msg}
    except urllib.error.URLError as exc:
        return {"ok": False, "error": f"Network error: {exc.reason}"}
    except (TimeoutError, OSError) as exc:
        return {"ok": False, "error": f"Request failed: {exc}"}

    try:
        parsed = json.loads(raw_resp) if raw_resp.strip() else {}
    except json.JSONDecodeError as exc:
        return {
            "ok": False,
            "status_code": status_code,
            "error": f"Invalid JSON response: {exc}",
        }

    if not isinstance(parsed, dict):
        return {
            "ok": False,
            "status_code": status_code,
            "error": "Unexpected non-object JSON response from feedback endpoint",
        }

    result = dict(parsed)
    result.setdefault("ok", 200 <= status_code < 300)
    result.setdefault("status_code", status_code)
    return result
