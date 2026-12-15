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

import concurrent.futures
import datetime as _dt
import hashlib
import json
import os
import platform
import re
import secrets
import shutil
import socket
import sqlite3
import ssl
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_bool_env, wbc_path_env, wbc_str_env
from whole_body_compute.core.sqlite_db import connect_sqlite
from whole_body_compute.harness_digest import classify_file_hog
from whole_body_compute.redaction import redact_secrets

BUNDLE_SCHEMA_VERSION = 1

DEFAULT_WBC_RUN_DIR = Path.home() / ".whole_body_compute" / "run"
DEFAULT_DIAGNOSTICS_DIR = Path.home() / ".whole_body_compute" / "diagnostics"

# Upper bound on bytes read per Claude Code `.jsonl` transcript to prevent OOM.
MAX_CLAUDE_JSONL_BYTES = 8 * 1024 * 1024

DEFAULT_FEEDBACK_ENDPOINT = "https://wholebodycompute.com/api/feedback"
DEFAULT_POSTHOG_QUERY_URL = "https://us.posthog.com/api/projects/730830/query/"
DIAGNOSTIC_FEEDBACK_EVENT = "wbc_diagnostic_bundle_submitted"
RECEIPT_ID_RE = re.compile(r"^WBC-DIAG-[A-Z0-9]{6,12}$")
_RECEIPT_ID_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
MAX_FEEDBACK_BUNDLE_BYTES = 96 * 1024
FEEDBACK_CATEGORIES = ("bug", "feature", "diagnostics")

_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes", "on"})
_TRUNCATION_NOTICE = "\n\n...[truncated to fit 96 KiB upload limit]\n"
_MACOS_SYSTEM_ROOT_SYMLINKS = frozenset({"/var", "/tmp", "/etc"})
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _is_safe_path(target: Path, root: Path | None = None) -> bool:
    """Refuse symlinks on `target`, its parent, or any non-system ancestor / `root` component."""
    try:
        if target.is_symlink() or target.parent.is_symlink():
            return False
        for anc in target.parents:
            if os.name == "posix" and sys.platform == "darwin" and str(anc) in _MACOS_SYSTEM_ROOT_SYMLINKS:
                continue
            if anc.is_symlink():
                return False
        if root is not None:
            if root.is_symlink():
                return False
            resolved_root = root.resolve()
            rel = target.relative_to(root)
            cur = root
            for part in rel.parts:
                cur = cur / part
                if cur.is_symlink():
                    return False
                if cur.exists() and not cur.resolve().is_relative_to(resolved_root):
                    return False
        return True
    except (OSError, ValueError):
        return False


def _is_secure_or_loopback_url(url: str) -> bool:
    """Allow `https://` anywhere, or `http://` strictly on loopback (`127.0.0.1`, `localhost`, `::1`)."""
    try:
        parsed = urllib.parse.urlparse(url)
    except ValueError:
        return False
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if not host:
        return False
    if scheme == "https":
        return True
    return scheme == "http" and host in _LOOPBACK_HOSTS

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
            if anonymize_paths:
                if key_hint in _PATH_LIKE_KEYS:
                    s = scrub_bundle_text(val, anonymize_paths=False, home_dirs=prefixes)
                    return anonymize_path(s, home_dirs=prefixes)
                if key_hint in _BASENAME_KEYS:
                    s = scrub_bundle_text(val, anonymize_paths=False, home_dirs=prefixes)
                    return anonymize_filename(s)
                return scrub_bundle_text(val, anonymize_paths=True, home_dirs=prefixes)
            return scrub_bundle_text(val, anonymize_paths=False, home_dirs=prefixes)
        return val

    return _walk(obj, key_hint=_key_hint.lower())


def _detect_install_provenance() -> dict[str, str]:
    """Detect WBC version and install channel without subprocesses."""
    app_version = "unknown"
    wbc_file = ""
    try:
        import whole_body_compute as _wbc

        app_version = str(getattr(_wbc, "__version__", "unknown") or "unknown")
        wbc_file = str(getattr(_wbc, "__file__", "") or "")
    except Exception:  # noqa: BLE001, S110
        pass

    exe = str(sys.executable or "")
    install_method = "unknown"
    if ".app/Contents/" in exe or ".app/Contents/" in wbc_file:
        install_method = "macos_app"
    elif wbc_file:
        p = Path(wbc_file).resolve()
        if any((parent / ".git").exists() for parent in p.parents[:4]):
            install_method = "editable_git"
        elif "/.local/share/uv/" in exe or "/.cache/uv/" in wbc_file:
            install_method = "uv"
        elif "site-packages" in wbc_file or "dist-packages" in wbc_file:
            install_method = "pip"

    return {
        "app_version": app_version,
        "install_method": install_method,
    }


def _estimate_model_cache_gb(
    home_dir: Path,
    *,
    max_entries: int = 800,
    max_sec: float = 0.05,
) -> float | None:
    """Fast, strictly bounded estimate of local model cache footprint in GB."""
    roots = [
        home_dir / ".cache" / "huggingface" / "hub",
        home_dir / ".whole_body_compute" / "models",
    ]
    total_bytes = 0
    seen_any = False
    scanned = 0
    deadline = time.monotonic() + max_sec

    for root in roots:
        if not root.is_dir() or root.is_symlink():
            continue
        seen_any = True
        stack: list[Path] = [root]
        while stack and scanned < max_entries and time.monotonic() < deadline:
            cur = stack.pop()
            try:
                with os.scandir(cur) as it:
                    for entry in it:
                        scanned += 1
                        if scanned > max_entries or time.monotonic() >= deadline:
                            break
                        try:
                            if entry.is_symlink():
                                continue
                            if entry.is_dir(follow_symlinks=False):
                                stack.append(Path(entry.path))
                            elif entry.is_file(follow_symlinks=False):
                                total_bytes += entry.stat(follow_symlinks=False).st_size
                        except OSError:
                            continue
            except OSError:
                continue

    if not seen_any:
        return None
    return round(total_bytes / (1024**3), 2)


def _collect_hardware_vitals(
    vitals_fn: Callable[[], dict[str, Any]] | None = None,
    *,
    home_dir: Path | None = None,
    isolated: bool = False,
) -> dict[str, Any]:
    """Collect read-only hardware/RAM/disk vitals without slow subprocesses or mutations."""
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
        "disk_free_gb": None,
        "disk_total_gb": None,
        "model_cache_gb": None,
        "available": False,
    }
    if platform.system() == "Darwin":
        mac_ver = platform.mac_ver()[0]
        if mac_ver:
            vitals["macos_version"] = mac_ver

    disk_target = home_dir if (home_dir is not None and home_dir.exists()) else Path.home()
    try:
        du = shutil.disk_usage(disk_target)
        vitals["disk_free_gb"] = round(du.free / (1024**3), 1)
        vitals["disk_total_gb"] = round(du.total / (1024**3), 1)
    except OSError:
        pass

    if not isolated:
        vitals["model_cache_gb"] = _estimate_model_cache_gb(disk_target)

    try:
        from whole_body_compute.local.supervisor import ThermalSupervisor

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


def _probe_loopback_port(host: str, port: int, timeout_sec: float = 0.025) -> bool:
    """Fast non-mutating TCP liveness check on loopback."""
    try:
        with socket.create_connection((host, int(port)), timeout=timeout_sec):
            return True
    except OSError:
        return False


def _collect_service_ports(
    *,
    isolated: bool,
    port_probe_fn: Callable[[str, int], bool] | None = None,
) -> dict[str, Any]:
    """Probe local WBC & local-model loopback service ports (read-only, <5ms total)."""
    if isolated and port_probe_fn is None:
        return {"available": False, "ports": {}}

    probe = port_probe_fn or _probe_loopback_port
    defaults = {
        "local_scout": 9379,
        "proxy": int(wbc_str_env("WBC_PROXY_PORT", "9381") or "9381"),
        "foveal_memory": int(wbc_str_env("WBC_FOVEAL_PORT", "9382") or "9382"),
        "telemetry": int(wbc_str_env("WBC_TELEMETRY_PORT", "9383") or "9383"),
        "inferssd": 8080,
        "ollama": 11434,
    }
    ports_out: dict[str, dict[str, Any]] = {}
    for svc, port in defaults.items():
        try:
            online = bool(probe("127.0.0.1", port))
        except Exception:  # noqa: BLE001
            online = False
        ports_out[svc] = {"port": int(port), "online": online}
    return {"available": True, "ports": ports_out}


def _collect_host_wiring(*, home_dir: Path) -> dict[str, dict[str, Any]]:
    """Read-only check of AI host presence and WBC hook/plugin wiring."""
    hosts: dict[str, dict[str, Any]] = {}

    def _file_contains_wbc(path: Path) -> bool:
        try:
            if not path.is_file() or path.is_symlink():
                return False
            raw = path.read_text(encoding="utf-8", errors="ignore")[:65536]
            return any(
                marker in raw
                for marker in (
                    "body-immune-hook",
                    "body_immune_hook",
                    "whole-body-immune-gate",
                    "whole-body-compute",
                    "whole_body_compute",
                )
            )
        except OSError:
            return False

    # Antigravity
    ag_dir = home_dir / ".gemini" / "antigravity"
    ag_plugin = home_dir / ".gemini" / "config" / "plugins" / "whole-body-compute-plugin"
    ag_hooks = home_dir / ".gemini" / "config" / "hooks.json"
    hosts["antigravity"] = {
        "detected": ag_dir.is_dir() or ag_plugin.is_dir() or ag_hooks.is_file(),
        "hooks_wired": ag_plugin.is_dir() or _file_contains_wbc(ag_hooks),
    }

    # Claude Code
    cc_dir = home_dir / ".claude"
    cc_settings = cc_dir / "settings.json"
    hosts["claude_code"] = {
        "detected": cc_dir.is_dir(),
        "hooks_wired": _file_contains_wbc(cc_settings),
    }

    # Cursor
    cur_dir = home_dir / ".cursor"
    cur_hooks = cur_dir / "hooks.json"
    hosts["cursor"] = {
        "detected": cur_dir.is_dir(),
        "hooks_wired": _file_contains_wbc(cur_hooks),
    }

    # Codex
    codex_dir = home_dir / ".codex"
    codex_cfg = codex_dir / "config.toml"
    hosts["codex"] = {
        "detected": codex_dir.is_dir(),
        "hooks_wired": _file_contains_wbc(codex_cfg),
    }

    # Hermes
    hermes_dir = home_dir / ".hermes"
    hermes_cfg = hermes_dir / "config.yaml"
    hosts["hermes"] = {
        "detected": hermes_dir.is_dir(),
        "hooks_wired": hermes_cfg.is_file() and _file_contains_wbc(hermes_cfg)
        or (hermes_cfg.is_file() and "body-coder-mlx" in hermes_cfg.read_text(encoding="utf-8", errors="ignore")[:16384]),
    }

    return hosts


_LOG_ERROR_LINE_RE = re.compile(
    r"(?:\b(?:ERROR|CRITICAL|FATAL)\b|Traceback \(most recent call last\)|"
    r"\b[A-Z][A-Za-z0-9_]*(?:Error|Exception):|\bHTTP\s+5\d\d\b|\bOOM\b)",
)
_LOG_BENIGN_ERROR_RE = re.compile(
    r"(?:\b0\s+errors?\b|\berrors?\s*[:=]\s*0\b|\bno\s+errors?\b)",
    re.IGNORECASE,
)
_LOG_LEADING_TS_RE = re.compile(
    r"^(?:\[?\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?\]?\s*|"
    r"\[?(?:INFO|WARN|WARNING|ERROR|CRITICAL|FATAL)\]?\s*[:|-]?\s*)+",
    re.IGNORECASE,
)
_LOG_HEX_OR_NUM_RE = re.compile(r"\b0x[0-9a-fA-F]+\b|\bpid[=:\s]+\d+\b", re.IGNORECASE)


def _collect_recent_errors(
    *,
    logs_dir: Path | None,
    max_age_hours: float = 24.0,
    max_tail_bytes: int = 65536,
    max_files: int = 15,
    max_groups: int = 10,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Scan bounded tails of recent WBC log files for grouped error/traceback signatures."""
    if logs_dir is None or logs_dir.is_symlink() or not logs_dir.is_dir():
        return {"available": False, "total_error_lines": 0, "files_scanned": 0, "groups": []}

    eff_now = float(now_ts) if now_ts is not None else time.time()
    cutoff_mtime = eff_now - (max_age_hours * 3600.0)

    candidates: list[tuple[float, Path]] = []
    try:
        for entry in logs_dir.iterdir():
            if entry.is_symlink() or not entry.is_file():
                continue
            if entry.suffix.lower() not in (".log", ".err"):
                continue
            try:
                st = entry.stat()
            except OSError:
                continue
            if st.st_size <= 0 or st.st_mtime < cutoff_mtime:
                continue
            candidates.append((st.st_mtime, entry))
    except OSError:
        return {"available": False, "total_error_lines": 0, "files_scanned": 0, "groups": []}

    candidates.sort(key=lambda pair: pair[0], reverse=True)
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    total_lines = 0
    files_scanned = 0

    for _, log_path in candidates[:max_files]:
        files_scanned += 1
        try:
            with log_path.open("rb") as fh:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                start = max(0, size - max_tail_bytes)
                fh.seek(start)
                chunk = fh.read(max_tail_bytes).decode("utf-8", errors="replace")
        except OSError:
            continue

        lines = chunk.splitlines()
        if start > 0 and lines:
            lines = lines[1:]  # drop partial first line after seek

        for raw_line in lines:
            line = raw_line.strip()
            if not line or len(line) < 6:
                continue
            if not _LOG_ERROR_LINE_RE.search(line) or _LOG_BENIGN_ERROR_RE.search(line):
                continue
            total_lines += 1
            norm = _LOG_LEADING_TS_RE.sub("", line).strip()
            norm = _LOG_HEX_OR_NUM_RE.sub("<id>", norm)
            sig = norm[:100].lower()
            gkey = (log_path.name, sig)
            if gkey not in grouped:
                grouped[gkey] = {
                    "log_file": log_path.name,
                    "count": 1,
                    "sample": norm[:160],
                }
            else:
                grouped[gkey]["count"] += 1

    top_groups = sorted(
        grouped.values(),
        key=lambda g: (g["count"], g["log_file"]),
        reverse=True,
    )[:max_groups]

    return {
        "available": True,
        "window_hours": int(max_age_hours),
        "files_scanned": files_scanned,
        "total_error_lines": total_lines,
        "groups": top_groups,
    }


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
            subagent_stats={},
            flush_stats={},
        )
        if not isinstance(summary, dict):
            return {"available": False, "reason": "invalid_summary"}
        direct_tokens = int(summary.get("direct_tokens_saved") or 0)
        usd_raw = next(
            (
                summary.get(k)
                for k in (
                    "estimated_usd_saved",
                    "api_dollars_saved_est",
                    "unified_dollars_saved_est",
                    "shield_api_dollars_saved_est",
                    "api_dollars_saved_direct",
                )
                if summary.get(k) is not None
            ),
            None,
        )
        if usd_raw is None and direct_tokens > 0 and summary.get("price_per_m_usd"):
            usd_raw = (direct_tokens / 1_000_000.0) * float(summary["price_per_m_usd"])
        return {
            "available": True,
            "window": window_str,
            "total_events": int(summary.get("total_events") or 0),
            "direct_tokens_saved": direct_tokens,
            "cumulative_tokens_saved": int(
                summary.get("cumulative_tokens_saved")
                or direct_tokens
                or 0
            ),
            "estimated_usd_saved": round(float(usd_raw or 0.0), 4),
            "time_saved_sec": round(float(summary.get("time_saved_sec") or 0.0), 2),
            "secrets_scrubbed": int(
                summary.get("secrets_scrubbed") or summary.get("secrets_blocked") or 0
            ),
            "active_model": str(summary.get("active_model") or ""),
        }
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "reason": f"unavailable ({type(exc).__name__})"}


_MAX_SUPPORT_BUNDLE_REFLEX_GATES = 10


def _summarize_reflex_gates(
    raw_reflex: dict[str, Any],
    *,
    max_gates: int = _MAX_SUPPORT_BUNDLE_REFLEX_GATES,
    include_raw_gates: bool = False,
) -> dict[str, Any]:
    """Summarize reflex_gates telemetry without embedding thousands of per-repo rows."""
    raw_gates = [g for g in (raw_reflex.get("gates") or []) if isinstance(g, dict)]
    graduated_count = 0
    by_gate_id: dict[str, dict[str, int]] = {}
    for g in raw_gates:
        gid = str(g.get("gate_id") or "unknown")
        is_grad = str(g.get("state") or "").lower() == "graduated"
        if is_grad:
            graduated_count += 1
        bucket = by_gate_id.setdefault(gid, {"entries": 0, "graduated": 0, "samples": 0})
        bucket["entries"] += 1
        if is_grad:
            bucket["graduated"] += 1
        bucket["samples"] += int(g.get("sample_count") or 0)

    if include_raw_gates or len(raw_gates) <= max_gates:
        selected_gates = raw_gates
        truncated = 0
    else:
        ranked = sorted(
            raw_gates,
            key=lambda g: (
                1 if str(g.get("state") or "").lower() == "graduated" else 0,
                int(g.get("sample_count") or 0),
                float(g.get("cv_accuracy") or 0.0),
            ),
            reverse=True,
        )
        selected_gates = ranked[:max_gates]
        truncated = len(raw_gates) - len(selected_gates)

    out: dict[str, Any] = {
        "initialized": bool(raw_reflex.get("initialized")),
        "total_samples": int(raw_reflex.get("total_samples") or 0),
        "pending_scouts": int(raw_reflex.get("pending_scouts") or 0),
        "short_tag": str(raw_reflex.get("short_tag") or ""),
        "total_gate_entries": len(raw_gates),
        "graduated_count": graduated_count,
        "shadow_count": len(raw_gates) - graduated_count,
        "by_gate_id": by_gate_id,
        "gates": selected_gates,
    }
    if truncated > 0:
        out["gates_truncated"] = truncated
    return out


def _collect_per_gate_telemetry(
    *,
    days: int,
    dot_db_path: Path | None,
    reflex_db_path: Path | None,
    isolated: bool,
    now_ts: float | None = None,
    include_raw_reflex_gates: bool = False,
) -> dict[str, Any]:
    """Read per-gate telemetry from `dot_memory.db` and `reflex_gates.sqlite` via `?mode=ro`.

    Strictly non-locking and never creates missing database files.
    """
    eff_days = max(1, int(days))
    eff_now = float(now_ts) if now_ts is not None else time.time()
    cutoff_ts = eff_now - (eff_days * 86400.0)

    resolved_dot: Path | None
    if dot_db_path is not None:
        resolved_dot = dot_db_path
    elif not isolated:
        try:
            from whole_body_compute.local.dot_memory import _resolve_default_dot_db_path

            resolved_dot = _resolve_default_dot_db_path()
        except Exception:  # noqa: BLE001
            resolved_dot = Path.home() / ".whole_body_compute" / "dot_memory.db"
    else:
        resolved_dot = None

    resolved_reflex: Path | None
    if reflex_db_path is not None:
        resolved_reflex = reflex_db_path
    elif not isolated:
        resolved_reflex = Path.home() / ".whole_body_compute" / "reflex_gates.sqlite"
    else:
        resolved_reflex = None

    dot_gates: dict[str, dict[str, Any]] = {}
    dot_exists = bool(
        resolved_dot is not None and not resolved_dot.is_symlink() and resolved_dot.is_file()
    )
    if dot_exists and resolved_dot is not None:
        try:
            with connect_sqlite(resolved_dot, readonly=True, busy_timeout_ms=1500) as conn:
                has_ledger = bool(
                    conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='shield_savings_ledger'"
                    ).fetchone()
                )
                if has_ledger:
                    rows = conn.execute(
                        """
                        SELECT
                            event_type,
                            COALESCE(tokens_saved, 0) AS tokens_saved,
                            COALESCE(secrets_blocked, 0) AS secrets_blocked,
                            COALESCE(latency_ms, 0.0) AS latency_ms
                        FROM shield_savings_ledger
                        WHERE timestamp >= ?
                        """,
                        (cutoff_ts,),
                    ).fetchall()
                    gate_buckets: dict[str, dict[str, Any]] = {}
                    for ev_type, tok_saved, sec_blk, lat_ms in rows:
                        gkey = str(ev_type or "unknown")
                        bucket = gate_buckets.setdefault(
                            gkey,
                            {
                                "events": 0,
                                "tokens_saved": 0,
                                "secrets_blocked": 0,
                                "latencies": [],
                                "slow_events": 0,
                            },
                        )
                        bucket["events"] += 1
                        bucket["tokens_saved"] += int(tok_saved or 0)
                        bucket["secrets_blocked"] += int(sec_blk or 0)
                        lat_val = float(lat_ms or 0.0)
                        bucket["latencies"].append(lat_val)
                        if lat_val >= 2000.0:
                            bucket["slow_events"] += 1

                    sorted_gates = sorted(
                        gate_buckets.items(),
                        key=lambda kv: (kv[1]["tokens_saved"], kv[1]["events"]),
                        reverse=True,
                    )
                    for gkey, b in sorted_gates:
                        lats = sorted(b["latencies"])
                        n_lat = len(lats)
                        avg_lat = (sum(lats) / n_lat) if n_lat else 0.0
                        p95_idx = min(n_lat - 1, max(0, int((0.95 * n_lat) + 0.999999) - 1)) if n_lat else 0
                        p95_lat = lats[p95_idx] if n_lat else 0.0
                        dot_gates[gkey] = {
                            "events": b["events"],
                            "tokens_saved": b["tokens_saved"],
                            "secrets_blocked": b["secrets_blocked"],
                            "avg_latency_ms": round(avg_lat, 2),
                            "p95_latency_ms": round(p95_lat, 2),
                            "slow_events": b["slow_events"],
                        }
        except (sqlite3.Error, OSError):
            pass

    shadow_evals: dict[str, Any] = {"exists": False, "total_evaluations": 0, "gates": {}}
    if dot_exists and resolved_dot is not None:
        try:
            from whole_body_compute.local.dot_memory import (
                get_shadow_evaluation_summary_readonly,
            )

            raw_shadow = get_shadow_evaluation_summary_readonly(
                db_path=resolved_dot,
                window_sec=float(eff_days) * 86400.0,
            )
            if isinstance(raw_shadow, dict):
                shadow_evals = raw_shadow
        except Exception:  # noqa: BLE001, S110
            pass

    reflex_summary: dict[str, Any] = {"initialized": False, "gates": []}
    reflex_exists = bool(
        resolved_reflex is not None
        and not resolved_reflex.is_symlink()
        and resolved_reflex.is_file()
    )
    if reflex_exists and resolved_reflex is not None:
        try:
            from whole_body_compute.local.reflex_gate import (
                get_reflex_gate_status_summary,
            )

            raw_reflex = get_reflex_gate_status_summary(
                db_path=resolved_reflex,
                dot_db_path=resolved_dot if dot_exists else None,
            )
            if isinstance(raw_reflex, dict):
                reflex_summary = _summarize_reflex_gates(
                    raw_reflex,
                    include_raw_gates=include_raw_reflex_gates,
                )
        except Exception:  # noqa: BLE001, S110
            pass

    available = bool(
        dot_gates
        or int(shadow_evals.get("total_evaluations") or 0) > 0
        or reflex_summary.get("initialized")
    )
    return {
        "available": available,
        "dot_db_present": dot_exists,
        "reflex_db_present": reflex_exists,
        "dot_memory_gates": dot_gates,
        "shadow_evaluations": shadow_evals,
        "reflex_gates": reflex_summary,
    }


def _collect_organ_vitals_snapshot(
    organ_report: dict[str, Any] | None = None,
    organ_report_fn: Callable[[], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Collect sanitized 10-organ vitals without triggering WindowServer/audio/GPU work."""
    raw_report: dict[str, Any] | None = None
    if isinstance(organ_report, dict):
        raw_report = dict(organ_report)
    elif organ_report_fn is not None:
        try:
            candidate = organ_report_fn()
            if isinstance(candidate, dict):
                raw_report = dict(candidate)
        except Exception:  # noqa: BLE001
            raw_report = None
    else:
        try:
            from whole_body_compute.doctor import check_10_organs

            raw_report = check_10_organs()
        except Exception:  # noqa: BLE001
            raw_report = None

    if not isinstance(raw_report, dict):
        return {"available": False, "overall_status": "unknown", "total_organs": 0, "organs": []}

    organs_out: list[dict[str, Any]] = []
    for org in raw_report.get("organs") or []:
        if not isinstance(org, dict):
            continue
        vs = dict(org.get("vital_signs")) if isinstance(org.get("vital_signs"), dict) else {}
        if isinstance(vs.get("reflex_gates"), dict):
            rg_raw = vs["reflex_gates"]
            vs["reflex_gates"] = {
                "initialized": bool(rg_raw.get("initialized")),
                "total_samples": int(rg_raw.get("total_samples") or 0),
                "pending_scouts": int(rg_raw.get("pending_scouts") or 0),
                "short_tag": str(rg_raw.get("short_tag") or ""),
                "total_gate_entries": len(rg_raw.get("gates") or []),
                "omitted_duplicate": "see per_gate_telemetry.reflex_gates",
            }
        organs_out.append(
            {
                "organ_num": str(org.get("organ_num") or ""),
                "name": str(org.get("name") or ""),
                "subsystem": str(org.get("subsystem") or ""),
                "status": str(org.get("status") or "unknown"),
                "latency_ms": round(float(org.get("latency_ms") or 0.0), 2),
                "details": str(org.get("details") or ""),
                "vital_signs": vs,
            }
        )

    return {
        "available": True,
        "overall_status": str(raw_report.get("overall_status") or "unknown"),
        "elapsed_ms": round(float(raw_report.get("elapsed_ms") or 0.0), 2),
        "total_organs": int(raw_report.get("total_organs") or len(organs_out)),
        "organs": organs_out,
        "storage_smart": (
            dict(raw_report["storage_smart"])
            if isinstance(raw_report.get("storage_smart"), dict)
            else {}
        ),
        "toolchain": (
            dict(raw_report["toolchain"])
            if isinstance(raw_report.get("toolchain"), dict)
            else {}
        ),
    }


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

    # Deduplicate/merge identical hogs (e.g. multiple anonymous `unknown` json_data rows).
    merged_hogs: dict[tuple[str, str, str], dict[str, Any]] = {}
    for h in hogs:
        label = str(h.get("path") or h.get("basename") or "unknown")
        fclass = str(h.get("file_class") or "other")
        sbucket = str(h.get("size_bucket") or "none")
        mkey = (label, fclass, sbucket)
        if mkey not in merged_hogs:
            entry = dict(h)
            entry["reads"] = int(h.get("reads") or 0)
            entry["size_bytes"] = int(h.get("size_bytes") or 0)
            entry["file_count"] = int(h.get("file_count") or 1)
            merged_hogs[mkey] = entry
        else:
            existing = merged_hogs[mkey]
            existing["reads"] = int(existing.get("reads") or 0) + int(h.get("reads") or 0)
            existing["size_bytes"] = max(
                int(existing.get("size_bytes") or 0),
                int(h.get("size_bytes") or 0),
            )
            existing["file_count"] = int(existing.get("file_count") or 1) + int(h.get("file_count") or 1)

    deduped_hogs = list(merged_hogs.values())
    deduped_hogs.sort(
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
        "top_context_hogs": deduped_hogs[:10],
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
            if not _is_safe_path(Path(full_p), claude_dir):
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
                        if b'"usage"' not in raw_line and b'"isSidechain"' not in raw_line:
                            continue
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
        top_sessions = _collect_claude_top_sessions(
            claude_dir,
            days=days,
            limit=10,
            now_ts=now_ts,
        )
        props = digest.to_posthog_properties()
        hogs = list(getattr(digest, "local_context_hogs", []) or [])[:10]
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
    dot_db_path: Path | str | None = None,
    reflex_db_path: Path | str | None = None,
    logs_dir: Path | str | None = None,
    vitals_fn: Callable[[], dict[str, Any]] | None = None,
    port_probe_fn: Callable[[str, int], bool] | None = None,
    include_organ_vitals: bool = False,
    organ_report: dict[str, Any] | None = None,
    organ_report_fn: Callable[[], dict[str, Any]] | None = None,
    include_raw_reflex_gates: bool = False,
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
        for p in (
            run_dir,
            home_dir,
            claude_dir,
            hermes_snapshot_path,
            hermes_home,
            savings_db_path,
            dot_db_path,
            reflex_db_path,
        )
    )

    resolved_home = Path(home_dir).expanduser() if home_dir is not None else Path.home()
    resolved_run_dir = (
        Path(run_dir).expanduser()
        if run_dir is not None
        else (resolved_home / ".whole_body_compute" / "run")
    )
    if hermes_snapshot_path is not None:
        resolved_snapshot = Path(hermes_snapshot_path).expanduser()
    else:
        run_snapshot = resolved_run_dir / "hermes_snapshot.json"
        root_snapshot = resolved_home / ".whole_body_compute" / "hermes_snapshot.json"
        resolved_snapshot = (
            run_snapshot
            if (run_snapshot.is_file() and not run_snapshot.is_symlink())
            else (
                root_snapshot
                if (root_snapshot.is_file() and not root_snapshot.is_symlink())
                else run_snapshot
            )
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
    resolved_dot_db: Path | None = (
        Path(dot_db_path).expanduser()
        if dot_db_path is not None
        else (
            resolved_home / ".whole_body_compute" / "dot_memory.db"
            if isolated
            else None
        )
    )
    resolved_reflex_db: Path | None = (
        Path(reflex_db_path).expanduser()
        if reflex_db_path is not None
        else (
            resolved_home / ".whole_body_compute" / "reflex_gates.sqlite"
            if isolated
            else None
        )
    )

    resolved_logs_dir: Path | None = (
        Path(logs_dir).expanduser()
        if logs_dir is not None
        else (resolved_home / ".whole_body_compute" / "logs")
    )

    home_dirs_for_mask: list[Path | str] = [resolved_home]
    if home_dir is not None:
        home_dirs_for_mask.append(Path.home())

    provenance = _detect_install_provenance()
    want_organs = bool(include_organ_vitals or organ_report is not None or organ_report_fn is not None)

    # Overlap subprocess/I/O-bound collectors (thermal/pmset, ports, organ checks)
    # with CPU/JSON-bound collectors on the main thread to avoid CPython GIL thrash.
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        f_vitals = pool.submit(
            _collect_hardware_vitals,
            vitals_fn=vitals_fn,
            home_dir=resolved_home,
            isolated=isolated,
        )
        f_ports = pool.submit(
            _collect_service_ports,
            isolated=isolated,
            port_probe_fn=port_probe_fn,
        )
        f_organs = (
            pool.submit(
                _collect_organ_vitals_snapshot,
                organ_report=organ_report,
                organ_report_fn=organ_report_fn,
            )
            if want_organs
            else None
        )

        host_wiring = _collect_host_wiring(home_dir=resolved_home)
        hermes = _collect_hermes_snapshot(resolved_snapshot)
        recent_errors = _collect_recent_errors(
            logs_dir=resolved_logs_dir,
            now_ts=eff_now,
        )
        per_gate = _collect_per_gate_telemetry(
            days=eff_days,
            dot_db_path=resolved_dot_db,
            reflex_db_path=resolved_reflex_db,
            isolated=isolated,
            now_ts=eff_now,
            include_raw_reflex_gates=include_raw_reflex_gates,
        )
        savings = _collect_shield_savings(
            days=eff_days,
            savings_db_path=resolved_savings_db,
            isolated=isolated,
        )
        claude_code = _collect_claude_code_section(
            days=eff_days,
            claude_dir=resolved_claude_dir,
            now_ts=eff_now,
        )

        vitals = f_vitals.result()
        service_ports = f_ports.result()
        organ_vitals_res = f_organs.result() if f_organs is not None else None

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
        "app_version": provenance["app_version"],
        "install_method": provenance["install_method"],
        "privacy": {
            "secrets_scrubbed": True,
            "emails_scrubbed": True,
            "phones_scrubbed": True,
            "home_masked": True,
            "paths_anonymized": bool(anonymize_paths),
            "metadata_only": True,
        },
        "hardware_vitals": vitals,
        "service_ports": service_ports,
        "host_wiring": host_wiring,
        "shield_savings": savings,
        "per_gate_telemetry": per_gate,
        "hermes": hermes,
        "claude_code": claude_code,
        "routing_headers": routing,
        "hygiene_audit": hygiene,
        "recent_errors": recent_errors,
    }
    if organ_vitals_res is not None:
        raw_bundle["organ_vitals"] = organ_vitals_res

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
    if bundle.get("app_version") or bundle.get("install_method"):
        lines.append(
            f"- **WBC Version:** `{bundle.get('app_version', 'unknown')}` "
            f"(install: `{bundle.get('install_method', 'unknown')}`)"
        )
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
    if vitals.get("disk_free_gb") is not None:
        disk_line = (
            f"- **Disk:** free `{vitals.get('disk_free_gb')}` GB / "
            f"total `{vitals.get('disk_total_gb')}` GB"
        )
        if vitals.get("model_cache_gb") is not None:
            disk_line += f" | **Model Cache:** `{vitals.get('model_cache_gb')}` GB"
        lines.append(disk_line)

    svc_ports = bundle.get("service_ports") if isinstance(bundle.get("service_ports"), dict) else {}
    ports_map = svc_ports.get("ports") if isinstance(svc_ports.get("ports"), dict) else {}
    if svc_ports.get("available") and ports_map:
        port_tags = [
            f"`{name}:{info.get('port')}={'up' if info.get('online') else 'down'}`"
            for name, info in ports_map.items()
            if isinstance(info, dict)
        ]
        if port_tags:
            lines.append(f"- **Services:** {', '.join(port_tags)}")

    hwiring = bundle.get("host_wiring") if isinstance(bundle.get("host_wiring"), dict) else {}
    if hwiring:
        host_tags = []
        for hname, hinfo in hwiring.items():
            if not isinstance(hinfo, dict):
                continue
            state = "wired" if hinfo.get("hooks_wired") else ("detected" if hinfo.get("detected") else "not_found")
            host_tags.append(f"`{hname}={state}`")
        if host_tags:
            lines.append(f"- **Host Wiring:** {', '.join(host_tags)}")

    org_v = bundle.get("organ_vitals") if isinstance(bundle.get("organ_vitals"), dict) else {}
    if org_v.get("available"):
        org_count = int(org_v.get("total_organs") or len(org_v.get("organs") or []))
        org_heading = (
            f"## 1b. {org_count}-Organ Health Vitals"
            if org_count > 0
            else "## 1b. Organ Health Vitals"
        )
        lines.extend(
            [
                "",
                org_heading,
                "",
                (
                    f"- **Overall:** `{org_v.get('overall_status', 'unknown')}` "
                    f"| **Organs:** `{org_count}` "
                    f"| **Elapsed:** `{org_v.get('elapsed_ms', 0.0)}ms`"
                ),
            ]
        )
        for org in org_v.get("organs") or []:
            if not isinstance(org, dict):
                continue
            lines.append(
                f"- **[{org.get('organ_num', '')}] {org.get('name', '')}:** "
                f"`{org.get('status', 'unknown')}` ({org.get('latency_ms', 0.0)}ms) — {org.get('details', '')}"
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

    pg = bundle.get("per_gate_telemetry") if isinstance(bundle.get("per_gate_telemetry"), dict) else {}
    if pg:
        lines.extend(["", "## 2b. Per-Gate Telemetry (Read-Only)", ""])
        dot_gates = pg.get("dot_memory_gates") if isinstance(pg.get("dot_memory_gates"), dict) else {}
        if dot_gates:
            lines.append("### DotMemory Shield Ledger Gates")
            for gname, ginfo in sorted(dot_gates.items()):
                if not isinstance(ginfo, dict):
                    continue
                lat_part = ""
                avg_lat = float(ginfo.get("avg_latency_ms") or 0.0)
                p95_lat = float(ginfo.get("p95_latency_ms") or 0.0)
                slow_cnt = int(ginfo.get("slow_events") or 0)
                if avg_lat > 0.0 or p95_lat > 0.0:
                    lat_part = f", latency=`avg {avg_lat:.1f}ms / p95 {p95_lat:.1f}ms`"
                    if slow_cnt > 0:
                        lat_part += f" (slow>=2s: `{slow_cnt}`)"
                lines.append(
                    f"- `{gname}`: events=`{ginfo.get('events', 0)}`, "
                    f"tokens_saved=`{ginfo.get('tokens_saved', 0):,}`, "
                    f"secrets_blocked=`{ginfo.get('secrets_blocked', 0)}`{lat_part}"
                )
        sh_eval = pg.get("shadow_evaluations") if isinstance(pg.get("shadow_evaluations"), dict) else {}
        if int(sh_eval.get("total_evaluations") or 0) > 0:
            lines.append(f"- **Shadow Evaluations (`dot_memory.db`):** `{sh_eval.get('total_evaluations', 0)}`")
        rg = pg.get("reflex_gates") if isinstance(pg.get("reflex_gates"), dict) else {}
        if rg.get("initialized"):
            lines.append(
                f"- **SpinalReflexGate:** `{rg.get('short_tag', '')}` "
                f"(samples=`{rg.get('total_samples', 0)}`)"
            )
        if not dot_gates and int(sh_eval.get("total_evaluations") or 0) == 0 and not rg.get("initialized"):
            lines.append("- _No per-gate telemetry recorded in window._")

    lines.extend(["", "## 3. Hermes Fleet Snapshot", ""])
    hermes = bundle.get("hermes") if isinstance(bundle.get("hermes"), dict) else {}
    if hermes.get("available"):
        fleet = hermes.get("fleet") if isinstance(hermes.get("fleet"), dict) else {}
        win_h = hermes.get("window_hours")
        win_part = f" | **Window:** `{int(win_h)}h`" if isinstance(win_h, (int, float)) and win_h > 0 else ""
        lines.append(
            f"- **Observed (UTC):** `{hermes.get('observed_at_iso', '')}`"
            f"{win_part} "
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
                fcnt = int(h.get("file_count") or 1)
                if label == "unknown" and fcnt > 1:
                    label = f"unknown ({fcnt} files)"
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
                fcnt = int(h.get("file_count") or 1)
                if label == "unknown" and fcnt > 1:
                    label = f"unknown ({fcnt} files)"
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
        try:
            from whole_body_compute.hygiene_audit import format_hygiene_markdown_lines
        except ImportError:
            format_hygiene_markdown_lines = None  # type: ignore[assignment]

        if format_hygiene_markdown_lines is not None:
            lines.extend(["", "## 6. Local Hygiene Audit", ""])
            lines.extend(format_hygiene_markdown_lines(hyg))

    rec_err = bundle.get("recent_errors") if isinstance(bundle.get("recent_errors"), dict) else {}
    if rec_err.get("available"):
        err_groups = rec_err.get("groups") if isinstance(rec_err.get("groups"), list) else []
        lines.extend(
            [
                "",
                f"## 7. Recent Errors & Warnings (Last {rec_err.get('window_hours', 24)}h, Scrubbed)",
                "",
                (
                    f"- **Log Files Scanned:** `{rec_err.get('files_scanned', 0)}` "
                    f"| **Matched Lines:** `{rec_err.get('total_error_lines', 0)}` "
                    f"| **Unique Signatures:** `{len(err_groups)}`"
                ),
            ]
        )
        if err_groups:
            for g in err_groups[:10]:
                if not isinstance(g, dict):
                    continue
                lines.append(
                    f"- `{g.get('log_file', 'unknown')}` (`{g.get('count', 1)}x`): `{g.get('sample', '')}`"
                )
        else:
            lines.append("- _No errors or tracebacks detected in recent logs._")

    lines.append("")
    raw_md = "\n".join(lines)
    return scrub_bundle_text(
        raw_md,
        anonymize_paths=anonymize_paths,
        home_dirs=home_dirs,
    )


def _atomic_write_text_0600(path: Path, content: str) -> None:
    """Atomically write UTF-8 text to `path` with strict `0o600` permissions."""
    if not _is_safe_path(path):
        raise ValueError(f"Refusing to write through symlink: {path}")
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
    *,
    file_prefix: str = "support-bundle",
    timestamp_fmt: str = "%Y%m%d-%H%M",
) -> tuple[Path, Path]:
    """Resolve `(markdown_path, json_path)` for the support/diagnostic bundle."""
    slug = _dt.datetime.fromtimestamp(now_ts, tz=_dt.timezone.utc).strftime(timestamp_fmt)
    if out_path is None or str(out_path).strip() == "":
        return (
            run_dir / f"{file_prefix}-{slug}.md",
            run_dir / f"{file_prefix}-{slug}.json",
        )

    raw_str = str(out_path)
    target = Path(raw_str).expanduser()
    if not _is_safe_path(target):
        raise ValueError(f"Refusing symlink output path: {target}")
    if target.is_dir() or raw_str.endswith(("/", "\\")):
        return (
            target / f"{file_prefix}-{slug}.md",
            target / f"{file_prefix}-{slug}.json",
        )
    suffix = target.suffix.lower()
    if suffix == ".json":
        return target.with_suffix(".md"), target
    if suffix in (".md", ".markdown"):
        return target, target.with_suffix(".json")
    if suffix == "":
        return target.with_suffix(".md"), target.with_suffix(".json")
    return target, target.with_suffix(".json")


def export_doctor_diagnostics(
    *,
    out_path: Path | str | None = None,
    days: int = 7,
    anonymize_paths: bool = False,
    diagnostics_dir: Path | str | None = None,
    run_dir: Path | str | None = None,
    home_dir: Path | str | None = None,
    claude_dir: Path | str | None = None,
    hermes_snapshot_path: Path | str | None = None,
    hermes_home: Path | str | None = None,
    savings_db_path: Path | str | None = None,
    dot_db_path: Path | str | None = None,
    reflex_db_path: Path | str | None = None,
    vitals_fn: Callable[[], dict[str, Any]] | None = None,
    organ_report: dict[str, Any] | None = None,
    organ_report_fn: Callable[[], dict[str, Any]] | None = None,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Collect, scrub, and atomically write `body doctor --export` `.json` + `.md` (`0o600`)."""
    eff_now = float(now_ts) if now_ts is not None else time.time()
    resolved_home = Path(home_dir).expanduser() if home_dir is not None else Path.home()
    env_diag_dir = wbc_path_env("WBC_DIAGNOSTICS_DIR")
    if diagnostics_dir is not None:
        resolved_diag_dir = Path(diagnostics_dir).expanduser()
    elif env_diag_dir is not None:
        resolved_diag_dir = env_diag_dir
    else:
        resolved_diag_dir = resolved_home / ".whole_body_compute" / "diagnostics"

    bundle = collect_support_bundle(
        days=days,
        anonymize_paths=anonymize_paths,
        run_dir=run_dir,
        home_dir=home_dir,
        claude_dir=claude_dir,
        hermes_snapshot_path=hermes_snapshot_path,
        hermes_home=hermes_home,
        savings_db_path=savings_db_path,
        dot_db_path=dot_db_path,
        reflex_db_path=reflex_db_path,
        vitals_fn=vitals_fn,
        include_organ_vitals=True,
        organ_report=organ_report,
        organ_report_fn=organ_report_fn,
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

    md_path, json_path = _resolve_output_paths(
        out_path,
        resolved_diag_dir,
        eff_now,
        file_prefix="doctor-export",
        timestamp_fmt="%Y%m%d-%H%M%S",
    )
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
    return wbc_bool_env("WBC_OFFLINE") or wbc_bool_env("WBC_AIRGAP")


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
    receipt_id: str = "",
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
            "disk_free_gb",
            "disk_total_gb",
            "model_cache_gb",
            "thermal_state",
        )
        if k in vitals
    }
    summary: dict[str, Any] = {
        "generated_at": str(bundle.get("generated_at_iso") or ""),
        "days": int(bundle.get("window_days") or max(1, int(days))),
        "schema_version": int(bundle.get("schema_version") or BUNDLE_SCHEMA_VERSION),
        "app_version": str(bundle.get("app_version") or "unknown"),
        "install_method": str(bundle.get("install_method") or "unknown"),
        "hardware": hardware,
    }
    if receipt_id:
        summary["receipt_id"] = receipt_id
    sav = bundle.get("shield_savings") if isinstance(bundle.get("shield_savings"), dict) else {}
    if sav.get("available") and "estimated_usd_saved" in sav:
        summary["savings_usd"] = sav["estimated_usd_saved"]
    pg = bundle.get("per_gate_telemetry") if isinstance(bundle.get("per_gate_telemetry"), dict) else {}
    if pg.get("available"):
        summary["per_gate_telemetry"] = {
            "dot_memory_gates": pg.get("dot_memory_gates") or {},
            "shadow_total": int((pg.get("shadow_evaluations") or {}).get("total_evaluations") or 0),
            "reflex_short_tag": str((pg.get("reflex_gates") or {}).get("short_tag") or ""),
        }
    org_v = bundle.get("organ_vitals") if isinstance(bundle.get("organ_vitals"), dict) else {}
    if org_v.get("available"):
        summary["organ_overall_status"] = str(org_v.get("overall_status") or "unknown")
        summary["organ_count"] = int(org_v.get("total_organs") or 0)
    hyg = bundle.get("hygiene_audit") if isinstance(bundle.get("hygiene_audit"), dict) else {}
    if hyg:
        summary["hygiene_flagged_checks"] = int(hyg.get("flagged_checks") or 0)
    rec_err = bundle.get("recent_errors") if isinstance(bundle.get("recent_errors"), dict) else {}
    if rec_err.get("available"):
        summary["recent_error_lines"] = int(rec_err.get("total_error_lines") or 0)
        summary["recent_error_groups"] = len(rec_err.get("groups") or [])
    return scrub_bundle_data(
        summary,
        anonymize_paths=anonymize_paths,
        home_dirs=home_dirs,
    )


def generate_diagnostic_receipt_id() -> str:
    """Generate a short diagnostic receipt ID (`WBC-DIAG-XXXXXX`)."""
    suffix = "".join(secrets.choice(_RECEIPT_ID_ALPHABET) for _ in range(6))
    return f"WBC-DIAG-{suffix}"


def validate_receipt_id(receipt_id: str) -> str:
    """Strictly validate a diagnostic receipt ID (`^WBC-DIAG-[A-Z0-9]{6,12}$`)."""
    cleaned = str(receipt_id or "").strip()
    if not RECEIPT_ID_RE.fullmatch(cleaned):
        raise ValueError(
            "Invalid receipt ID format (expected WBC-DIAG-XXXXXX with 6-12 uppercase alphanumeric chars)."
        )
    return cleaned


def _build_ssl_context() -> ssl.SSLContext | None:
    """Build an SSLContext using certifi or macOS/OpenSSL CA bundles when available."""
    try:
        import certifi  # type: ignore[import-untyped]

        cafile = certifi.where()
        if cafile and Path(cafile).is_file():
            return ssl.create_default_context(cafile=cafile)
    except (ImportError, OSError, ssl.SSLError):
        cafile = ""

    for candidate in (
        "/etc/ssl/cert.pem",
        "/opt/homebrew/etc/openssl@3/cert.pem",
        "/usr/local/etc/openssl@3/cert.pem",
    ):
        if Path(candidate).is_file():
            try:
                return ssl.create_default_context(cafile=candidate)
            except (OSError, ssl.SSLError):
                return None
    return None


def _urlopen_with_ssl(req: urllib.request.Request, *, timeout: float) -> Any:
    """Call `urllib.request.urlopen` with an explicit CA context when unmocked."""
    urlopen_fn = urllib.request.urlopen
    if getattr(urlopen_fn, "__module__", "") == "urllib.request":
        ctx = _build_ssl_context()
        if ctx is not None:
            return urlopen_fn(req, timeout=timeout, context=ctx)
    return urlopen_fn(req, timeout=timeout)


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
    include_organ_vitals: bool | None = None,
    precollected_bundle: dict[str, Any] | None = None,
    **collect_kwargs: Any,
) -> dict[str, Any]:
    """Submit opt-in feedback and/or a scrubbed diagnostic support bundle."""
    norm_category = str(category or "bug").strip().lower()
    if norm_category not in FEEDBACK_CATEGORIES:
        return {"ok": False, "error": f"Invalid category: {norm_category}"}

    if norm_category == "diagnostics":
        include_bundle = True
        if include_organ_vitals is None:
            include_organ_vitals = True

    home_dir_kw = collect_kwargs.get("home_dir")
    home_dirs_for_mask: list[Path | str] | None = None
    if home_dir_kw is not None:
        home_dirs_for_mask = [Path(home_dir_kw).expanduser(), Path.home()]

    raw_title = str(title or "").strip()
    raw_description = str(description or "").strip()
    clean_email = redact_secrets(str(contact_email or "").strip())

    if norm_category in ("bug", "feature") and not raw_title and not raw_description:
        return {"ok": False, "error": "Please provide a title or description."}

    clean_title = scrub_bundle_text(
        raw_title,
        anonymize_paths=bool(anonymize_paths),
        home_dirs=home_dirs_for_mask,
    )
    clean_description = scrub_bundle_text(
        raw_description,
        anonymize_paths=bool(anonymize_paths),
        home_dirs=home_dirs_for_mask,
    )

    if is_airgap_active():
        return {
            "ok": False,
            "airgap_active": True,
            "error": (
                "Air-gap mode active (WBC_OFFLINE / WBC_AIRGAP); upload blocked. "
                "Run `body support-bundle` to save locally."
            ),
        }

    client_receipt_id = generate_diagnostic_receipt_id() if norm_category == "diagnostics" else ""
    bundle_markdown = ""
    bundle_summary: dict[str, Any] = {}
    if include_bundle:
        bundle = (
            precollected_bundle
            if isinstance(precollected_bundle, dict)
            else collect_support_bundle(
                days=days,
                anonymize_paths=anonymize_paths,
                include_organ_vitals=bool(include_organ_vitals),
                **collect_kwargs,
            )
        )
        raw_md = format_support_bundle_markdown(
            bundle,
            anonymize_paths=anonymize_paths,
            home_dirs=home_dirs_for_mask,
        )
        bundle_markdown = _truncate_utf8_markdown(raw_md, min(MAX_FEEDBACK_BUNDLE_BYTES, 65536))
        bundle_summary = _build_bundle_summary(
            bundle,
            days=days,
            anonymize_paths=anonymize_paths,
            home_dirs=home_dirs_for_mask,
            receipt_id=client_receipt_id,
        )

    target_url = str(
        endpoint or wbc_str_env("WBC_FEEDBACK_URL", DEFAULT_FEEDBACK_ENDPOINT)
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
    if client_receipt_id:
        payload["receipt_id"] = client_receipt_id

    encoded_payload = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if len(encoded_payload) > MAX_FEEDBACK_BUNDLE_BYTES and bundle_markdown:
        overhead = len(encoded_payload) - len(bundle_markdown.encode("utf-8"))
        safe_md_budget = max(512, MAX_FEEDBACK_BUNDLE_BYTES - overhead - 512)
        payload["bundle_markdown"] = _truncate_utf8_markdown(raw_md, min(safe_md_budget, 65536))
        encoded_payload = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    req = urllib.request.Request(
        target_url,
        data=encoded_payload,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": f"whole-body-compute/{app_version}",
        },
        method="POST",
    )

    try:
        with _urlopen_with_ssl(req, timeout=float(timeout_sec)) as resp:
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
    if result.get("ok") and client_receipt_id:
        srv_rid = str(result.get("receipt_id") or "").strip()
        if not RECEIPT_ID_RE.fullmatch(srv_rid):
            result["receipt_id"] = client_receipt_id
    return result


def fetch_diagnostic_bundle(
    receipt_id: str,
    *,
    out_path: Path | str | None = None,
    endpoint: str | None = None,
    posthog_query_url: str | None = None,
    timeout_sec: float = 10.0,
) -> dict[str, Any]:
    """Fetch a submitted diagnostic bundle by `RECEIPT_ID` (`WBC-DIAG-XXXXXX`).

    Lookup order:
      1) Edge `GET https://wholebodycompute.com/api/feedback/<RECEIPT_ID>`
         (using `WBC_DIAGNOSTICS_READ_TOKEN` or `WBC_SUPPORT_FETCH_TOKEN` if set).
      2) PostHog project `#730830` Query API (`POSTHOG_PERSONAL_API_KEY` or
         `WBC_POSTHOG_READ_KEY`) querying `wbc_diagnostic_bundle_submitted`.
    """
    try:
        clean_id = validate_receipt_id(receipt_id)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    if is_airgap_active():
        return {
            "ok": False,
            "airgap_active": True,
            "error": "Air-gap mode active (WBC_OFFLINE / WBC_AIRGAP); remote fetch blocked.",
        }

    try:
        from whole_body_compute import __version__ as app_version
    except Exception:  # noqa: BLE001
        app_version = "0.0.0"

    edge_base = str(
        endpoint or wbc_str_env("WBC_FEEDBACK_URL", DEFAULT_FEEDBACK_ENDPOINT)
    ).strip().rstrip("/")
    if not edge_base.startswith(("https://", "http://")):
        return {"ok": False, "error": f"Invalid feedback endpoint URL: {edge_base}"}

    edge_err = ""
    fetched_record: dict[str, Any] | None = None
    fetch_source = ""

    # 1. Try Edge GET /api/feedback/<RECEIPT_ID>
    edge_url = f"{edge_base}/{clean_id}"
    edge_headers = {
        "Accept": "application/json",
        "User-Agent": f"whole-body-compute/{app_version}",
    }
    edge_token = (
        wbc_str_env("WBC_DIAGNOSTICS_READ_TOKEN")
        or wbc_str_env("WBC_SUPPORT_FETCH_TOKEN")
    )
    if edge_token:
        if not _is_secure_or_loopback_url(edge_base):
            return {
                "ok": False,
                "error": (
                    "Refusing to send Authorization token over non-HTTPS endpoint "
                    f"(only https:// or loopback allowed): {edge_base}"
                ),
            }
        edge_headers["Authorization"] = f"Bearer {edge_token}"

    edge_req = urllib.request.Request(edge_url, headers=edge_headers, method="GET")
    try:
        with _urlopen_with_ssl(edge_req, timeout=float(timeout_sec)) as resp:
            raw_edge = resp.read().decode("utf-8", errors="replace")
            status_code = int(getattr(resp, "status", 200) or 200)
        if 200 <= status_code < 300 and raw_edge.strip():
            parsed_edge = json.loads(raw_edge)
            if isinstance(parsed_edge, dict) and parsed_edge.get("ok", True):
                inner_rec = parsed_edge.get("record")
                fetched_record = dict(inner_rec) if isinstance(inner_rec, dict) else parsed_edge
                fetch_source = "edge"
    except urllib.error.HTTPError as exc:
        edge_err = f"Edge HTTP {exc.code}: {exc.reason}"
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        edge_err = f"Edge error: {exc}"

    # 2. Fallback to PostHog project #730830 Query API
    ph_err = ""
    if fetched_record is None:
        ph_key = (
            os.environ.get("POSTHOG_PERSONAL_API_KEY")
            or wbc_str_env("WBC_POSTHOG_READ_KEY")
            or ""
        ).strip()
        if not ph_key:
            key_file = Path.home() / ".whole_body_compute" / "posthog_personal_key"
            try:
                if key_file.is_file() and not key_file.is_symlink():
                    candidate = key_file.read_text(encoding="utf-8", errors="ignore").strip()
                    if candidate.startswith("phx_"):
                        ph_key = candidate
            except OSError:
                pass
        if not ph_key:
            ph_err = "PostHog read key not configured (set POSTHOG_PERSONAL_API_KEY or WBC_POSTHOG_READ_KEY)."
        else:
            ph_url = str(
                posthog_query_url
                or wbc_str_env("WBC_POSTHOG_QUERY_URL", DEFAULT_POSTHOG_QUERY_URL)
            ).strip()
            if not ph_url.startswith(("https://", "http://")):
                return {"ok": False, "error": f"Invalid PostHog query URL: {ph_url}"}
            if not _is_secure_or_loopback_url(ph_url):
                return {
                    "ok": False,
                    "error": (
                        "Refusing to send PostHog Authorization token over non-HTTPS URL "
                        f"(only https:// or loopback allowed): {ph_url}"
                    ),
                }
            hogql_payload = {
                "refresh": "force_blocking",
                "query": {
                    "kind": "HogQLQuery",
                    "query": (
                        "SELECT uuid, timestamp, properties FROM events "
                        f"WHERE event = '{DIAGNOSTIC_FEEDBACK_EVENT}' "
                        "AND properties.receipt_id = {receipt_id} "
                        "ORDER BY timestamp ASC LIMIT 1"
                    ),
                    "values": {"receipt_id": clean_id},
                },
            }
            ph_req = urllib.request.Request(
                ph_url,
                data=json.dumps(hogql_payload).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {ph_key}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "User-Agent": f"whole-body-compute/{app_version}",
                },
                method="POST",
            )
            try:
                with _urlopen_with_ssl(ph_req, timeout=float(timeout_sec)) as resp:
                    raw_ph = resp.read().decode("utf-8", errors="replace")
                parsed_ph = json.loads(raw_ph) if raw_ph.strip() else {}
                rows = parsed_ph.get("results") if isinstance(parsed_ph, dict) else None
                cols = parsed_ph.get("columns") if isinstance(parsed_ph, dict) else None
                if isinstance(rows, list) and rows:
                    first = rows[0]
                    row_props: Any = {}
                    row_ts: Any = ""
                    if isinstance(first, dict):
                        row_ts = first.get("timestamp") or ""
                        row_props = first.get("properties") or first
                    elif isinstance(first, list):
                        if isinstance(cols, list) and "properties" in cols:
                            p_idx = cols.index("properties")
                            row_props = first[p_idx] if p_idx < len(first) else {}
                            if "timestamp" in cols:
                                t_idx = cols.index("timestamp")
                                row_ts = first[t_idx] if t_idx < len(first) else ""
                        elif len(first) >= 3:
                            row_ts = first[1]
                            row_props = first[2]
                        elif len(first) >= 1:
                            row_props = first[-1]
                    if isinstance(row_props, str):
                        try:
                            row_props = json.loads(row_props)
                        except json.JSONDecodeError:
                            row_props = {}
                    if isinstance(row_props, dict):
                        fetched_record = {
                            "receipt_id": clean_id,
                            "timestamp": row_ts,
                            "bundle_summary": row_props.get("bundle_summary")
                            if isinstance(row_props.get("bundle_summary"), dict)
                            else {},
                            "bundle_markdown": str(row_props.get("bundle_markdown") or ""),
                            "bundle": row_props.get("bundle")
                            if isinstance(row_props.get("bundle"), dict)
                            else None,
                            "properties": row_props,
                        }
                        fetch_source = "posthog"
                else:
                    ph_err = f"Receipt {clean_id} not found in PostHog project #730830."
            except urllib.error.HTTPError as exc:
                ph_err = f"PostHog HTTP {exc.code}: {exc.reason}"
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                ph_err = f"PostHog error: {exc}"

    if fetched_record is None:
        details = "; ".join(p for p in (edge_err, ph_err) if p)
        return {
            "ok": False,
            "receipt_id": clean_id,
            "error": details or f"Diagnostic receipt {clean_id} not found.",
        }

    cleaned_record = scrub_bundle_data(fetched_record, anonymize_paths=False)
    if not isinstance(cleaned_record, dict):
        cleaned_record = {"receipt_id": clean_id, "data": cleaned_record}
    cleaned_record["receipt_id"] = clean_id
    cleaned_record["source"] = fetch_source

    result: dict[str, Any] = {
        "ok": True,
        "receipt_id": clean_id,
        "source": fetch_source,
        "bundle_markdown": str(cleaned_record.get("bundle_markdown") or ""),
        "record": cleaned_record,
    }

    if out_path is not None:
        target = Path(str(out_path)).expanduser()
        if not _is_safe_path(target):
            return {"ok": False, "receipt_id": clean_id, "error": f"Refusing symlink output path: {target}"}
        if target.is_dir() or str(out_path).endswith(("/", "\\")):
            json_path = target / f"{clean_id}.json"
        elif target.suffix.lower() in (".md", ".markdown"):
            json_path = target.with_suffix(".json")
        else:
            json_path = target if target.suffix.lower() == ".json" else target.with_suffix(".json")
        _atomic_write_text_0600(json_path, json.dumps(cleaned_record, indent=2, sort_keys=True) + "\n")
        result["json_path"] = str(json_path)
        result["permissions"] = "0600"
        md_body = str(cleaned_record.get("bundle_markdown") or "").strip()
        if md_body:
            md_path = json_path.with_suffix(".md")
            _atomic_write_text_0600(md_path, scrub_bundle_text(md_body) + "\n")
            result["markdown_path"] = str(md_path)

    return result
